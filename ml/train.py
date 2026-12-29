"""Training loop for Module 2 chest X-ray classifiers (run on Kaggle / Colab GPU).

Defaults follow V3 Section 5:
- ImageNet-pretrained DenseNet-121
- 3 sigmoid outputs (cardiomegaly, pleural effusion, consolidation)
- Weighted binary cross-entropy with uncertainty masking
- AdamW, lr=1e-4, batch_size=16-32, 5-10 epochs, early stopping on val mean AUROC

Includes CUDA mixed precision (fp16), tqdm ETA progress bars, and epoch-level resume.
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
    batch_size: int = 32,
    lr: float = 1e-4,
    patience: int = 3,
    seed: int = 42,
    num_workers: int = 2,
    use_amp: bool = True,
    resume: bool = False,
) -> dict[str, object]:
    """Train baseline (E1) or photo-robust (E3) classifier and save checkpoints."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None  # type: ignore[assignment]

    from ml.augment import (
        build_baseline_train_transform,
        build_eval_transform,
        build_photo_robust_transform,
    )
    from ml.dataset import ChestXrayManifestDataset, compute_pos_weights
    from ml.model import build_classifier

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_amp and device.type == "cuda")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Using device: {device} ({gpu_name}) | AMP fp16: {amp_enabled} | batch_size: {batch_size}", flush=True)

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

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_mem
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_mem
    )

    model = build_classifier(architecture=architecture, num_classes=len(FINDING_NAMES), pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    ckpt_path = out_path / f"{architecture}_{mode}_{uncertain_policy}_best.pt"
    last_ckpt_path = out_path / f"{architecture}_{mode}_{uncertain_policy}_last.pt"

    start_epoch = 1
    best_auroc = -1.0
    best_per_finding: dict[str, Optional[float]] = {}
    epochs_no_improve = 0
    history: list[dict[str, object]] = []

    if resume and last_ckpt_path.exists():
        state = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        best_auroc = float(state.get("best_val_mean_auroc", -1.0))
        best_per_finding = dict(state.get("best_val_per_finding_auroc", {}))
        epochs_no_improve = int(state.get("epochs_no_improve", 0))
        history = list(state.get("history", []))
        print(f"Resumed from {last_ckpt_path} at epoch {start_epoch} (best_auroc={best_auroc:.5f})", flush=True)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running_loss = 0.0
        iterator = (
            tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [train]", leave=False)
            if tqdm is not None
            else train_loader
        )
        for imgs, targets, masks in iterator:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(imgs)
                loss = masked_weighted_bce_loss(logits, targets, masks, pos_weight=pos_weight_tensor)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_loss = float(loss.item())
            running_loss += batch_loss * len(imgs)
            if tqdm is not None:
                iterator.set_postfix(loss=f"{batch_loss:.4f}")

        train_loss = running_loss / max(len(train_ds), 1)

        model.eval()
        all_logits, all_targets, all_masks = [], [], []
        val_iter = (
            tqdm(val_loader, desc=f"Epoch {epoch}/{epochs} [val]", leave=False)
            if tqdm is not None
            else val_loader
        )
        with torch.no_grad():
            for imgs, targets, masks in val_iter:
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    logits = model(imgs.to(device, non_blocking=True))
                all_logits.append(logits.float().cpu().numpy())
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
        print(json.dumps(row), flush=True)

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

        # Always save latest resumable checkpoint to Drive after each epoch
        torch.save(
            {
                "epoch": epoch,
                "architecture": architecture,
                "mode": mode,
                "uncertain_policy": uncertain_policy,
                "image_size": image_size,
                "findings": list(FINDING_NAMES),
                "state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_mean_auroc": best_auroc,
                "best_val_per_finding_auroc": best_per_finding,
                "epochs_no_improve": epochs_no_improve,
                "history": history,
                "seed": seed,
            },
            last_ckpt_path,
        )

        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch}.", flush=True)
            break

    summary = {
        "checkpoint": str(ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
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
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA fp16 mixed precision")
    parser.add_argument("--resume", action="store_true", help="Resume from *_last.pt checkpoint")
    args = parser.parse_args()
    train_model(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        image_root=args.image_root,
        out_dir=args.out_dir,
        architecture=args.architecture,
        mode=args.mode,
        uncertain_policy=args.uncertain_policy,
        image_size=args.image_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
        num_workers=args.num_workers,
        use_amp=not args.no_amp,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
