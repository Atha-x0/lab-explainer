"""Validation-only temperature scaling and Expected Calibration Error (ECE).

No torch required — pure Python/NumPy so it runs anywhere and tests fast.
"""

from __future__ import annotations

import math
from typing import Sequence


def sigmoid(x: float) -> float:
    x_clamped = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x_clamped))


def apply_temperature(logits: Sequence[Sequence[float]], temperature: float) -> list[list[float]]:
    """Scale logits by positive temperature and convert to probabilities."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    return [[sigmoid(val / temperature) for val in row] for row in logits]


def _masked_nll(
    logits: Sequence[Sequence[float]],
    targets: Sequence[Sequence[float]],
    masks: Sequence[Sequence[float]],
    temperature: float,
) -> float:
    eps = 1e-7
    total_loss = 0.0
    count = 0.0
    for logit_row, target_row, mask_row in zip(logits, targets, masks):
        for l_val, t_val, m_val in zip(logit_row, target_row, mask_row):
            if m_val <= 0.5:
                continue
            p = min(max(sigmoid(l_val / temperature), eps), 1.0 - eps)
            total_loss -= t_val * math.log(p) + (1.0 - t_val) * math.log(1.0 - p)
            count += 1.0
    return total_loss / max(count, 1.0)


def fit_temperature(
    logits: Sequence[Sequence[float]],
    targets: Sequence[Sequence[float]],
    masks: Sequence[Sequence[float]],
    min_temp: float = 0.1,
    max_temp: float = 5.0,
    steps: int = 99,
) -> float:
    """Find temperature T minimizing masked binary NLL on validation logits via grid search + refine."""
    best_t = 1.0
    best_nll = _masked_nll(logits, targets, masks, best_t)

    # Coarse grid search
    span = max_temp - min_temp
    for i in range(steps + 1):
        t = min_temp + (span * i / steps)
        nll = _masked_nll(logits, targets, masks, t)
        if nll < best_nll:
            best_nll = nll
            best_t = t

    # Fine refinement around best_t
    step_size = span / steps
    fine_min = max(min_temp, best_t - step_size)
    fine_max = min(max_temp, best_t + step_size)
    for i in range(51):
        t = fine_min + ((fine_max - fine_min) * i / 50.0)
        nll = _masked_nll(logits, targets, masks, t)
        if nll < best_nll:
            best_nll = nll
            best_t = t

    return round(best_t, 4)


def compute_ece(
    probs: Sequence[float],
    targets: Sequence[float],
    masks: Sequence[float] | None = None,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over valid binary predictions."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    valid_pairs: list[tuple[float, float]] = []
    for idx, (p, t) in enumerate(zip(probs, targets)):
        if masks is not None and masks[idx] <= 0.5:
            continue
        valid_pairs.append((min(max(float(p), 0.0), 1.0), float(t)))
    if not valid_pairs:
        return 0.0

    total = len(valid_pairs)
    ece = 0.0
    for b in range(n_bins):
        low = b / n_bins
        high = (b + 1) / n_bins
        if b == n_bins - 1:
            bin_items = [(p, t) for p, t in valid_pairs if low <= p <= high]
        else:
            bin_items = [(p, t) for p, t in valid_pairs if low <= p < high]
        if not bin_items:
            continue
        avg_conf = sum(p for p, _ in bin_items) / len(bin_items)
        avg_acc = sum(t for _, t in bin_items) / len(bin_items)
        ece += (len(bin_items) / total) * abs(avg_conf - avg_acc)
    return round(ece, 6)
