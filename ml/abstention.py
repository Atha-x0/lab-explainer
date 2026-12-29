"""Per-finding two-threshold abstention ('flag' / 'not_flagged' / 'uncertain').

Thresholds are tuned strictly on validation data and frozen before test evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ml.constants import DECISION_FLAG, DECISION_NOT_FLAGGED, DECISION_UNCERTAIN


@dataclass(frozen=True)
class AbstentionThresholds:
    low: float
    high: float

    def decide(self, probability: float) -> str:
        """Map calibrated probability to flag / not_flagged / uncertain."""
        if self.low >= self.high:
            raise ValueError(f"low threshold ({self.low}) must be < high threshold ({self.high})")
        if probability >= self.high:
            return DECISION_FLAG
        if probability <= self.low:
            return DECISION_NOT_FLAGGED
        return DECISION_UNCERTAIN


def evaluate_abstention(
    probs: Sequence[float],
    targets: Sequence[float],
    thresholds: AbstentionThresholds,
    masks: Sequence[float] | None = None,
) -> dict[str, float]:
    """Compute coverage, selective error rate, sensitivity, and specificity on accepted items."""
    total = 0
    accepted = 0
    tp = tn = fp = fn = 0

    for idx, (p, t) in enumerate(zip(probs, targets)):
        if masks is not None and masks[idx] <= 0.5:
            continue
        total += 1
        decision = thresholds.decide(float(p))
        if decision == DECISION_UNCERTAIN:
            continue
        accepted += 1
        pred = 1 if decision == DECISION_FLAG else 0
        actual = 1 if float(t) >= 0.5 else 0
        if pred == 1 and actual == 1:
            tp += 1
        elif pred == 0 and actual == 0:
            tn += 1
        elif pred == 1 and actual == 0:
            fp += 1
        else:
            fn += 1

    coverage = accepted / total if total else 0.0
    error_rate = (fp + fn) / accepted if accepted else 0.0
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "total": float(total),
        "accepted": float(accepted),
        "coverage": round(coverage, 4),
        "selective_error": round(error_rate, 4),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
    }


def tune_thresholds(
    probs: Sequence[float],
    targets: Sequence[float],
    masks: Sequence[float] | None = None,
    min_coverage: float = 0.60,
    target_sensitivity: float = 0.85,
    target_specificity: float = 0.80,
) -> tuple[AbstentionThresholds, dict[str, float]]:
    """Select (low, high) thresholds on validation data maximizing coverage within targets.

    Falls back to the lowest selective error candidate meeting min_coverage if targets
    are not jointly reachable on the validation split.
    """
    candidates_low = [round(x * 0.05, 2) for x in range(1, 10)]   # 0.05 .. 0.45
    candidates_high = [round(x * 0.05, 2) for x in range(11, 20)] # 0.55 .. 0.95

    best_meeting_targets: tuple[AbstentionThresholds, dict[str, float]] | None = None
    best_fallback: tuple[AbstentionThresholds, dict[str, float]] | None = None

    for low in candidates_low:
        for high in candidates_high:
            if low >= high:
                continue
            thr = AbstentionThresholds(low=low, high=high)
            metrics = evaluate_abstention(probs, targets, thr, masks=masks)
            if metrics["coverage"] < min_coverage:
                continue

            if (
                best_fallback is None
                or metrics["selective_error"] < best_fallback[1]["selective_error"]
                or (
                    metrics["selective_error"] == best_fallback[1]["selective_error"]
                    and metrics["coverage"] > best_fallback[1]["coverage"]
                )
            ):
                best_fallback = (thr, metrics)

            if (
                metrics["sensitivity"] >= target_sensitivity
                and metrics["specificity"] >= target_specificity
            ):
                if best_meeting_targets is None or metrics["coverage"] > best_meeting_targets[1]["coverage"]:
                    best_meeting_targets = (thr, metrics)

    if best_meeting_targets is not None:
        return best_meeting_targets
    if best_fallback is not None:
        return best_fallback
    default_thr = AbstentionThresholds(low=0.30, high=0.70)
    return default_thr, evaluate_abstention(probs, targets, default_thr, masks=masks)


def build_coverage_error_curve(
    probs: Sequence[float],
    targets: Sequence[float],
    masks: Sequence[float] | None = None,
) -> list[dict[str, float]]:
    """Build sorted symmetric abstention curve points for E4 reporting."""
    points: list[dict[str, float]] = []
    for margin in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        low = round(max(0.01, 0.5 - margin), 3)
        high = round(min(0.99, 0.5 + margin), 3)
        if low >= high:
            # Handle zero-margin midpoint cleanly by using tiny band
            low, high = 0.499, 0.501
        metrics = evaluate_abstention(probs, targets, AbstentionThresholds(low, high), masks=masks)
        metrics["low"] = low
        metrics["high"] = high
        points.append(metrics)
    return points
