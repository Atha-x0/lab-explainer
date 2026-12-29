"""Label encoding and PyTorch Dataset utilities for CheXpert / CheXphoto.

Uses lazy imports for torch/PIL so pure label-policy helpers can be tested
without installing heavy ML dependencies.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Optional, Sequence

from ml.constants import CHEXPERT_LABEL_COLUMNS

VALID_UNCERTAINTY_POLICIES = ("ignore", "positive")


def encode_label(raw_value: str | float | None, uncertain_policy: str = "ignore") -> tuple[float, float]:
    """Convert a CheXpert label into (target, mask).

    - '1' / 1.0  -> (1.0, 1.0)
    - '0' / 0.0 / '' / None -> (0.0, 1.0)
    - '-1' / -1.0 -> (0.0, 0.0) if policy=='ignore' else (1.0, 1.0) if policy=='positive'
    """
    if uncertain_policy not in VALID_UNCERTAINTY_POLICIES:
        raise ValueError(f"uncertain_policy must be one of {VALID_UNCERTAINTY_POLICIES}, got {uncertain_policy!r}")

    if raw_value is None:
        return (0.0, 1.0)
    text = str(raw_value).strip()
    if text in ("1", "1.0"):
        return (1.0, 1.0)
    if text in ("-1", "-1.0"):
        if uncertain_policy == "positive":
            return (1.0, 1.0)
        return (0.0, 0.0)
    return (0.0, 1.0)


def encode_row_labels(
    row: dict[str, str],
    label_columns: Sequence[str] = CHEXPERT_LABEL_COLUMNS,
    uncertain_policy: str = "ignore",
) -> tuple[list[float], list[float]]:
    """Encode all target findings in a CSV row into (targets, masks) lists."""
    targets: list[float] = []
    masks: list[float] = []
    for col in label_columns:
        t, m = encode_label(row.get(col), uncertain_policy=uncertain_policy)
        targets.append(t)
        masks.append(m)
    return targets, masks


def compute_pos_weights(
    rows: Sequence[dict[str, str]],
    label_columns: Sequence[str] = CHEXPERT_LABEL_COLUMNS,
    uncertain_policy: str = "ignore",
) -> list[float]:
    """Compute per-class positive weights (neg / pos) over valid masked labels."""
    n_classes = len(label_columns)
    pos = [0.0] * n_classes
    neg = [0.0] * n_classes
    for row in rows:
        targets, masks = encode_row_labels(row, label_columns, uncertain_policy)
        for i in range(n_classes):
            if masks[i] == 0.0:
                continue
            if targets[i] == 1.0:
                pos[i] += 1.0
            else:
                neg[i] += 1.0
    return [neg[i] / max(pos[i], 1.0) for i in range(n_classes)]


class ChestXrayManifestDataset:
    """Minimal PyTorch-compatible Dataset reading from a CheXpert/CheXphoto manifest CSV."""

    def __init__(
        self,
        manifest_csv: str | Path,
        image_root: str | Path,
        label_columns: Sequence[str] = CHEXPERT_LABEL_COLUMNS,
        uncertain_policy: str = "ignore",
        transform: Optional[Callable] = None,
    ) -> None:
        self.image_root = Path(image_root)
        self.label_columns = tuple(label_columns)
        self.uncertain_policy = uncertain_policy
        self.transform = transform

        with Path(manifest_csv).open("r", encoding="utf-8", newline="") as f:
            self.rows = list(csv.DictReader(f))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        import numpy as np
        import torch
        from PIL import Image

        row = self.rows[idx]
        img_path = self.image_root / row["Path"]
        image = Image.open(img_path).convert("RGB")
        img_np = np.array(image)

        if self.transform is not None:
            transformed = self.transform(image=img_np)
            img_tensor = transformed["image"]
        else:
            img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0

        targets, masks = encode_row_labels(
            row,
            label_columns=self.label_columns,
            uncertain_policy=self.uncertain_policy,
        )
        return (
            img_tensor,
            torch.tensor(targets, dtype=torch.float32),
            torch.tensor(masks, dtype=torch.float32),
        )
