"""Reproducible evaluation helpers for Module 2 experiments (E1–E5).

Computes per-finding and mean AUROC, 95% bootstrap confidence intervals,
ECE before/after temperature scaling, and coverage-error abstention tables.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Sequence

from ml.abstention import (
    AbstentionThresholds,
    build_coverage_error_curve,
    evaluate_abstention,
    tune_thresholds,
)
from ml.calibrate import apply_temperature, compute_ece, fit_temperature
from ml.constants import FINDING_NAMES


def _binary_auroc(y_true: Sequence[float], y_score: Sequence[float]) -> float | None:
    """Pure-Python Mann-Whitney U AUROC (no sklearn dependency for lightweight testing)."""
    positives = [float(s) for t, s in zip(y_true, y_score) if float(t) >= 0.5]
    negatives = [float(s) for t, s in zip(y_true, y_score) if float(t) < 0.5]
    if not positives or not negatives:
        return None
    wins = 0.0
    for p in positives:
        for n in negatives:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def bootstrap_auroc_ci(
    y_true: Sequence[float],
    y_score: Sequence[float],
    n_bootstrap: int = 500,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float | None]:
    """Compute point AUROC and percentile bootstrap confidence interval."""
    point = _binary_auroc(y_true, y_score)
    if point is None or len(y_true) < 4:
        return {"auroc": point, "ci_low": None, "ci_high": None}

    rng = random.Random(seed)
    n = len(y_true)
    samples: list[float] = []
    for _ in range(n_bootstrap):
        idxs = [rng.randrange(n) for _ in range(n)]
        bt = [y_true[i] for i in idxs]
        bs = [y_score[i] for i in idxs]
        auc = _binary_auroc(bt, bs)
        if auc is not None:
            samples.append(auc)

    if not samples:
        return {"auroc": round(point, 4), "ci_low": None, "ci_high": None}

    samples.sort()
    alpha = (1.0 - ci_level) / 2.0
    low_idx = max(0, int(alpha * (len(samples) - 1)))
    high_idx = min(len(samples) - 1, int((1.0 - alpha) * (len(samples) - 1)))
    return {
        "auroc": round(point, 4),
        "ci_low": round(samples[low_idx], 4),
        "ci_high": round(samples[high_idx], 4),
    }


def evaluate_predictions(
    val_logits: Sequence[Sequence[float]],
    val_targets: Sequence[Sequence[float]],
    val_masks: Sequence[Sequence[float]],
    test_logits: Sequence[Sequence[float]],
    test_targets: Sequence[Sequence[float]],
    test_masks: Sequence[Sequence[float]],
    n_bootstrap: int = 300,
    seed: int = 42,
) -> dict[str, object]:
    """Fit temperature & abstention thresholds on val ONLY, then evaluate frozen test set."""
    temp = fit_temperature(val_logits, val_targets, val_masks)
    val_probs = apply_temperature(val_logits, temp)
    test_probs_raw = apply_temperature(test_logits, 1.0)
    test_probs_cal = apply_temperature(test_logits, temp)

    per_finding: dict[str, dict[str, object]] = {}
    mean_auroc_values: list[float] = []
    frozen_thresholds: dict[str, dict[str, float]] = {}

    for idx, name in enumerate(FINDING_NAMES):
        vp = [row[idx] for row in val_probs]
        vt = [row[idx] for row in val_targets]
        vm = [row[idx] for row in val_masks]

        thr, val_abst = tune_thresholds(vp, vt, masks=vm)
        frozen_thresholds[name] = {"low": thr.low, "high": thr.high}

        tp_raw = [row[idx] for row in test_probs_raw]
        tp_cal = [row[idx] for row in test_probs_cal]
        tt = [row[idx] for row in test_targets]
        tm = [row[idx] for row in test_masks]

        valid_tt = [t for t, m in zip(tt, tm) if m > 0.5]
        valid_tp = [p for p, m in zip(tp_cal, tm) if m > 0.5]

        ci_res = bootstrap_auroc_ci(valid_tt, valid_tp, n_bootstrap=n_bootstrap, seed=seed + idx)
        if ci_res["auroc"] is not None:
            mean_auroc_values.append(float(ci_res["auroc"]))

        per_finding[name] = {
            "test_auroc_ci": ci_res,
            "ece_before": compute_ece(tp_raw, tt, masks=tm),
            "ece_after": compute_ece(tp_cal, tt, masks=tm),
            "val_abstention": val_abst,
            "test_abstention": evaluate_abstention(tp_cal, tt, thr, masks=tm),
            "test_coverage_error_curve": build_coverage_error_curve(tp_cal, tt, masks=tm),
        }

    mean_auroc = round(sum(mean_auroc_values) / len(mean_auroc_values), 4) if mean_auroc_values else None
    return {
        "temperature": temp,
        "frozen_thresholds": frozen_thresholds,
        "test_mean_auroc": mean_auroc,
        "per_finding": per_finding,
    }


def save_eval_report(report: dict[str, object], out_path: str | Path) -> Path:
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return target
