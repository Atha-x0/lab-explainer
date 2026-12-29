"""Unit tests for Version 3 Module 2 ML utilities (CPU-only, no datasets needed)."""

import math
import pytest
from PIL import Image, ImageDraw

from eval.xray_eval import evaluate_predictions
from ml.abstention import (
    AbstentionThresholds,
    build_coverage_error_curve,
    evaluate_abstention,
    tune_thresholds,
)
from ml.calibrate import apply_temperature, compute_ece, fit_temperature
from ml.dataset import compute_pos_weights, encode_label, encode_row_labels
from ml.quality_gate import check_xray_quality
from ml.split import (
    assert_no_patient_leakage,
    assign_patient_splits,
    extract_patient_id,
    filter_frontal_rows,
)


def test_patient_split_no_leakage_and_frontal_filter():
    rows = []
    for p in range(1, 11):
        pid = f"patient{p:05d}"
        rows.append(
            {
                "Path": f"CheXpert-v1.0-small/train/{pid}/study1/view1_frontal.jpg",
                "Frontal/Lateral": "Frontal",
                "Cardiomegaly": "1.0" if p % 2 == 0 else "0.0",
            }
        )
        # Same patient photo copy should stay in SAME split
        rows.append(
            {
                "Path": f"CheXphoto-v1.0/train/iPhone/{pid}/study1/view1_frontal.jpg",
                "Frontal/Lateral": "Frontal",
                "Cardiomegaly": "1.0" if p % 2 == 0 else "0.0",
            }
        )
        rows.append(
            {
                "Path": f"CheXpert-v1.0-small/train/{pid}/study1/view2_lateral.jpg",
                "Frontal/Lateral": "Lateral",
                "Cardiomegaly": "0.0",
            }
        )

    frontal = filter_frontal_rows(rows)
    assert len(frontal) == 20
    splits = assign_patient_splits(frontal, train_ratio=0.7, val_ratio=0.15, seed=42)
    assert_no_patient_leakage(splits)
    assert sum(len(v) for v in splits.values()) == 20
    assert extract_patient_id("CheXphoto/iPhone/patient00042/study2/view1.jpg") == "patient00042"


def test_patient_leakage_detector_raises():
    splits = {
        "train": [{"Path": "CheXpert/train/patient00001/study1/view1_frontal.jpg"}],
        "test": [{"Path": "CheXphoto/iPhone/patient00001/study2/view1_frontal.jpg"}],
    }
    with pytest.raises(AssertionError, match="Patient leakage"):
        assert_no_patient_leakage(splits)


def test_uncertainty_label_encoding_and_pos_weights():
    assert encode_label("1.0", "ignore") == (1.0, 1.0)
    assert encode_label("0.0", "ignore") == (0.0, 1.0)
    assert encode_label("", "ignore") == (0.0, 1.0)
    assert encode_label("-1.0", "ignore") == (0.0, 0.0)
    assert encode_label("-1.0", "positive") == (1.0, 1.0)

    row = {"Cardiomegaly": "1.0", "Pleural Effusion": "-1.0", "Consolidation": "0.0"}
    targets, masks = encode_row_labels(row, uncertain_policy="ignore")
    assert targets == [1.0, 0.0, 0.0]
    assert masks == [1.0, 0.0, 1.0]

    weights = compute_pos_weights([row, {"Cardiomegaly": "0.0", "Pleural Effusion": "1.0", "Consolidation": "0.0"}], uncertain_policy="ignore")
    assert weights[0] == pytest.approx(1.0)


def test_temperature_scaling_improves_overconfident_ece():
    # Overconfident logits (too large in magnitude relative to labels)
    logits = [[5.0], [-5.0], [5.0], [-5.0], [5.0], [-5.0], [5.0], [-5.0]]
    targets = [[1.0], [0.0], [1.0], [0.0], [0.0], [1.0], [1.0], [0.0]]
    masks = [[1.0]] * len(logits)

    raw_probs = [r[0] for r in apply_temperature(logits, 1.0)]
    raw_ece = compute_ece(raw_probs, [t[0] for t in targets])

    temp = fit_temperature(logits, targets, masks)
    assert temp > 1.0
    cal_probs = [r[0] for r in apply_temperature(logits, temp)]
    cal_ece = compute_ece(cal_probs, [t[0] for t in targets])
    assert cal_ece <= raw_ece


def test_abstention_thresholds_and_curve():
    thr = AbstentionThresholds(low=0.3, high=0.7)
    assert thr.decide(0.8) == "flag"
    assert thr.decide(0.2) == "not_flagged"
    assert thr.decide(0.5) == "uncertain"

    probs = [0.1, 0.15, 0.45, 0.55, 0.85, 0.9]
    targets = [0, 0, 1, 0, 1, 1]
    res = evaluate_abstention(probs, targets, thr)
    assert res["coverage"] == pytest.approx(4 / 6, abs=0.01)
    assert res["sensitivity"] == 1.0
    assert res["specificity"] == 1.0

    tuned_thr, tuned_metrics = tune_thresholds(probs, targets, min_coverage=0.6)
    assert tuned_thr.low < tuned_thr.high
    assert tuned_metrics["coverage"] >= 0.6

    curve = build_coverage_error_curve(probs, targets)
    assert len(curve) > 0


def test_quality_gate_rejects_bad_and_accepts_xray_like():
    dark = Image.new("RGB", (256, 256), (5, 5, 5))
    assert check_xray_quality(dark).status == "rejected_exposure"

    flat_gray = Image.new("RGB", (256, 256), (120, 120, 120))
    assert check_xray_quality(flat_gray).status == "rejected_blur"

    colorful = Image.new("RGB", (256, 256), (220, 40, 20))
    draw_c = ImageDraw.Draw(colorful)
    for x in range(0, 256, 16):
        draw_c.line([(x, 0), (x, 256)], fill=(20, 220, 40), width=4)
    assert check_xray_quality(colorful).status == "rejected_not_cxr"

    cxr_like = Image.new("RGB", (256, 256), (110, 110, 110))
    draw = ImageDraw.Draw(cxr_like)
    for y in range(20, 240, 18):
        draw.line([(40, y), (216, y)], fill=(175, 175, 175), width=3)
    draw.rectangle([(95, 50), (160, 200)], fill=(145, 145, 145))
    res = check_xray_quality(cxr_like)
    assert res.accepted is True
    assert res.status == "accepted"


def test_eval_predictions_pipeline():
    val_logits = [[3.0, -2.5, 0.2], [-2.5, 2.8, -0.3], [2.5, -2.0, 2.2], [-3.0, 2.2, -2.5], [2.0, 2.5, -2.2], [-2.2, -2.5, 2.5]]
    val_targets = [[1, 0, 1], [0, 1, 0], [1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1]]
    val_masks = [[1, 1, 1]] * len(val_logits)

    report = evaluate_predictions(
        val_logits, val_targets, val_masks,
        val_logits, val_targets, val_masks,
        n_bootstrap=50,
    )
    assert report["temperature"] > 0
    assert report["test_mean_auroc"] is not None
    assert set(report["frozen_thresholds"].keys()) == {"cardiomegaly", "pleural effusion", "consolidation"}
