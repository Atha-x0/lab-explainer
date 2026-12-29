"""Patient-wise splitting and leakage verification for CheXpert / CheXphoto.

Enforces zero patient overlap across train, validation, and test splits,
even when both digital X-rays and phone-photo copies share the same patient_ID.
"""

from __future__ import annotations

import csv
import random
import re
from pathlib import Path
from typing import Iterable, Mapping, Sequence

PATIENT_ID_PATTERN = re.compile(r"(patient\d+)", re.IGNORECASE)


def extract_patient_id(path_or_id: str) -> str:
    """Extract canonical patient ID (e.g., 'patient00001') from a CheXpert/CheXphoto path."""
    match = PATIENT_ID_PATTERN.search(path_or_id)
    if not match:
        raise ValueError(f"Could not extract patient_ID from path: {path_or_id!r}")
    return match.group(1).lower()


def filter_frontal_rows(rows: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """Keep only frontal-view rows (CheXpert column 'Frontal/Lateral' == 'Frontal')."""
    filtered: list[dict[str, str]] = []
    for row in rows:
        view_type = (row.get("Frontal/Lateral") or "").strip().lower()
        if view_type == "frontal":
            filtered.append(dict(row))
    return filtered


def assign_patient_splits(
    rows: Sequence[Mapping[str, str]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
    path_column: str = "Path",
) -> dict[str, list[dict[str, str]]]:
    """Deterministically split rows into train/val/test strictly by patient_ID."""
    if not (0.0 < train_ratio < 1.0) or not (0.0 < val_ratio < 1.0):
        raise ValueError("train_ratio and val_ratio must be strictly between 0 and 1.")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be strictly less than 1.0 to leave a test split.")

    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        raw_path = row.get(path_column, "")
        pid = extract_patient_id(raw_path)
        item = dict(row)
        item["patient_id"] = pid
        grouped.setdefault(pid, []).append(item)

    patient_ids = sorted(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(patient_ids)

    n_patients = len(patient_ids)
    n_train = max(1, int(round(n_patients * train_ratio)))
    n_val = max(1, int(round(n_patients * val_ratio)))
    if n_train + n_val >= n_patients and n_patients >= 3:
        n_train = max(1, n_patients - 2)
        n_val = 1

    train_pids = set(patient_ids[:n_train])
    val_pids = set(patient_ids[n_train : n_train + n_val])
    test_pids = set(patient_ids[n_train + n_val :])

    splits: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    for pid, items in grouped.items():
        if pid in train_pids:
            splits["train"].extend(items)
        elif pid in val_pids:
            splits["val"].extend(items)
        else:
            splits["test"].extend(items)

    assert_no_patient_leakage(splits)
    return splits


def assert_no_patient_leakage(
    splits: Mapping[str, Iterable[Mapping[str, str]]],
    path_column: str = "Path",
) -> None:
    """Raise AssertionError if any patient_ID appears in more than one split."""
    split_patients: dict[str, set[str]] = {}
    for split_name, rows in splits.items():
        pids: set[str] = set()
        for row in rows:
            pid = row.get("patient_id") or extract_patient_id(row.get(path_column, ""))
            pids.add(pid.lower())
        split_patients[split_name] = pids

    names = list(split_patients.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap = split_patients[a] & split_patients[b]
            if overlap:
                sample = sorted(overlap)[:5]
                raise AssertionError(
                    f"Patient leakage detected between {a!r} and {b!r}: {len(overlap)} shared patient(s), e.g. {sample}"
                )


def load_csv_rows(csv_path: str | Path) -> list[dict[str, str]]:
    """Load a CSV manifest into a list of dicts."""
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_rows(csv_path: str | Path, rows: Sequence[Mapping[str, str]]) -> None:
    """Write split manifest CSV rows."""
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with target.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_split_manifests(
    source_csv: str | Path,
    out_dir: str | Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, int]:
    """Read CheXpert CSV, keep frontal views only, split by patient, and save CSV manifests."""
    raw_rows = load_csv_rows(source_csv)
    frontal_rows = filter_frontal_rows(raw_rows)
    splits = assign_patient_splits(
        frontal_rows,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )
    out_path = Path(out_dir)
    counts: dict[str, int] = {}
    for split_name, rows in splits.items():
        write_csv_rows(out_path / f"{split_name}.csv", rows)
        counts[split_name] = len(rows)
    return counts


def inspect_csv_summary(csv_path: str | Path, label_cols: Sequence[str]) -> dict[str, object]:
    """Summarize columns, row count, frontal count, unique patients, and label counts."""
    rows = load_csv_rows(csv_path)
    columns = list(rows[0].keys()) if rows else []
    frontal = filter_frontal_rows(rows)
    patients = {
        extract_patient_id(r["Path"])
        for r in frontal
        if r.get("Path") and PATIENT_ID_PATTERN.search(r["Path"])
    }
    label_counts: dict[str, dict[str, int]] = {}
    for col in label_cols:
        counts = {"1": 0, "0": 0, "-1": 0, "blank": 0}
        for r in frontal:
            val = (r.get(col) or "").strip()
            if val in ("1", "1.0"):
                counts["1"] += 1
            elif val in ("0", "0.0"):
                counts["0"] += 1
            elif val in ("-1", "-1.0"):
                counts["-1"] += 1
            else:
                counts["blank"] += 1
        label_counts[col] = counts

    return {
        "columns": columns,
        "total_rows": len(rows),
        "frontal_rows": len(frontal),
        "unique_frontal_patients": len(patients),
        "label_counts": label_counts,
    }
