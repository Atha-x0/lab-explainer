"""Training loop for Module 2 chest X-ray classifiers (run on Kaggle / Colab GPU).

Defaults follow V3 Section 5:
- ImageNet-pretrained DenseNet-121
- 3 sigmoid outputs (cardiomegaly, pleural effusion, consolidation)
- Weighted binary cross-entropy with uncertainty masking
- AdamW, lr=1e-4, batch_size=16-32, 5-10 epochs, early stopping on val mean AUROC
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Optional

from ml.constants import CHEXPERT_LABEL_COLUMNS, DEFAULT_IMAGE_SIZE, FINDING_NAMES


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def masked_weighted_bce_loss(logits, targets, masks, pos_weight=None):
    """Compute BCEWithLogitsLoss ignoring masked (-1 / U-Ignore) entries."""
    import torch.nn.functional as F

    loss_matrix = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=pos_weight,
        reduction="none",
    )
    masked_loss = loss_matrix * masks
    denom = masks.sum().clamp_min(1.0)
    return masked_loss.sum() / denom


def compute_mean_auroc(y_true, y_prob, masks) -> tuple[float, dict[str, Optional[float]]]:
    """Compute per-finding and mean AUROC over valid (non-masked) labels."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    per_finding: dict[str, Optional[float]] = {}
    scores: list[float] = []
    for idx, name in enumerate(FINDING_NAMES):
        valid = masks[:, idx] > 0.5
        yt = y_true[valid, idx]
        yp = y_prob[valid, idx]
        if len(yt) == 0 or len(np.unique(yt)) < 2:
            per_finding[name] = None
            continue
        auc = float(roc_auc_score(yt, yp))
        per_finding[name] = auc
        scores.append(auc)
    mean_auc = float(sum(scores) / len(scores)) if scores else 0.0
    return mean_auc, per_finding


def train_model(
    train_csv: str | Path,
    val_csv: str | Path,
    image_root: str | Path,
    out_dir: str | Path,
    architecture: str = "densenet121",
    mode: str = "baseline",
    uncertain_policy: str = "ignore",
    image_size: int = DEFAULT_IMAGE_SIZE,
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 1e-4,
    patience: int = 3,
    seed: int = 42,
    num_workers: int = 2,
) -> dict[str, object]:
    """Train baseline (E1) or photo-robust (E3) classifier and save best checkpoint."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from ml.augment import (
        build_baseline_train_transform,
        build_eval_transform,
        build_photo_robust_transform,
    )
    from ml.dataset import ChestXrayManifestDataset, compute_pos_weights
    from ml.model import build_classifier

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_tf = (
        build_photo_robust_transform(image_size)
        if mode == "robust"
        else build_baseline_train_transform(image_size)
    )
    val_tf = build_eval_transform(image_size)

    train_ds = ChestXrayManifestDataset(
        train_csv, image_root, CHEXPERT_LABEL_COLUMNS, uncertain_policy, train_tf
    )
    val_ds = ChestXrayManifestDataset(
        val_csv, image_root, CHEXPERT_LABEL_COLUMNS, uncertain_policy, val_tf
    )

    pos_weights = compute_pos_weights(train_ds.rows, CHEXPERT_LABEL_COLUMNS, uncertain_policy)
    pos_weight_tensor = torch.tensor(pos_weights, dtype=torch.float32, device=device)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = build_classifier(architecture=architecture, num_classes=len(FINDING_NAMES), pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    best_auroc = -1.0
    best_per_finding: dict[str, Optional[float]] = {}
    epochs_no_improve = 0
    history: list[dict[str, object]] = []
    ckpt_path = out_path / f"{architecture}_{mode}_{uncertain_policy}_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, targets, masks in train_loader:
            imgs = imgs.to(device)
            targets = targets.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = masked_weighted_bce_loss(logits, targets, masks, pos_weight=pos_weight_tensor)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(imgs)

        train_loss = running_loss / max(len(train_ds), 1)

        model.eval()
        all_logits, all_targets, all_masks = [], [], []
        with torch.no_grad():
            for imgs, targets, masks in val_loader:
                logits = model(imgs.to(device))
                all_logits.append(logits.cpu().numpy())
                all_targets.append(targets.numpy())
                all_masks.append(masks.numpy())

        y_logits = np.concatenate(all_logits, axis=0)
        y_prob = 1.0 / (1.0 + np.exp(-np.clip(y_logits, -30, 30)))
        y_true = np.concatenate(all_targets, axis=0)
        y_mask = np.concatenate(all_masks, axis=0)
        val_auroc, per_finding = compute_mean_auroc(y_true, y_prob, y_mask)

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "val_mean_auroc": round(val_auroc, 5),
            "val_per_finding_auroc": per_finding,
        }
        history.append(row)
        print(json.dumps(row))

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            best_per_finding = per_finding
            epochs_no_improve = 0
            torch.save(
                {
                    "architecture": architecture,
                    "mode": mode,
                    "uncertain_policy": uncertain_policy,
                    "image_size": image_size,
                    "findings": list(FINDING_NAMES),
                    "state_dict": model.state_dict(),
                    "best_val_mean_auroc": best_auroc,
                    "best_val_per_finding_auroc": best_per_finding,
                    "seed": seed,
                },
                ckpt_path,
            )
            np.savez(
                out_path / f"{architecture}_{mode}_{uncertain_policy}_val_preds.npz",
                logits=y_logits,
                targets=y_true,
                masks=y_mask,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    summary = {
        "checkpoint": str(ckpt_path),
        "architecture": architecture,
        "mode": mode,
        "uncertain_policy": uncertain_policy,
        "best_val_mean_auroc": best_auroc,
        "best_val_per_finding_auroc": best_per_finding,
        "history": history,
    }
    (out_path / f"{architecture}_{mode}_{uncertain_policy}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train V3 Chest X-ray classifier")
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--architecture", default="densenet121")
    parser.add_argument("--mode", choices=("baseline", "robust"), default="baseline")
    parser.add_argument("--uncertain-policy", choices=("ignore", "positive"), default="ignore")
    parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    train_model(**vars(args))


if __name__ == "__main__":
    main()
