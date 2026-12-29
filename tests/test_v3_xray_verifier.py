"""Unit tests for Version 3 DB tables, Module 2 verifier, and X-ray pipeline."""

import pytest
from PIL import Image, ImageDraw
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from core.db import get_session_factory, init_db, seed_prototype_data
from core.models import ImageFinding, XrayStudy
from core.xray_explainer import (
    FIXED_SAFETY_LINE,
    XrayFindingInput,
    render_xray_safe_template,
    verify_xray_explanation,
)
from core.xray_pipeline import (
    process_xray_study,
    register_model_version,
    run_xray_explanation_pipeline,
)


def _make_session() -> Session:
    engine = create_engine("sqlite:///:memory:", future=True)
    init_db(engine)
    session = get_session_factory(engine)()
    seed_prototype_data(session)
    return session


def _make_cxr_like_image() -> Image.Image:
    img = Image.new("RGB", (256, 256), (110, 110, 110))
    draw = ImageDraw.Draw(img)
    for y in range(20, 240, 18):
        draw.line([(40, y), (216, y)], fill=(175, 175, 175), width=3)
    draw.rectangle([(95, 50), (160, 200)], fill=(145, 145, 145))
    return img


SAMPLE_FINDINGS = [
    XrayFindingInput(finding_name="cardiomegaly", decision="flag", probability=0.82),
    XrayFindingInput(finding_name="pleural effusion", decision="not_flagged", probability=0.11),
    XrayFindingInput(finding_name="consolidation", decision="uncertain", probability=0.51),
]


@pytest.mark.parametrize("language", ["English", "Hindi", "Marathi"])
def test_xray_safe_templates_pass_verifier_all_languages(language):
    session = _make_session()
    text = render_xray_safe_template(SAMPLE_FINDINGS, language=language)
    ver = verify_xray_explanation(session, text, SAMPLE_FINDINGS, language=language)
    assert ver.passed, f"{language} template failed: {ver.reasons}"


def test_xray_verifier_catches_injected_errors():
    session = _make_session()

    # 1. Banned "your x-ray is normal"
    bad_normal = render_xray_safe_template(SAMPLE_FINDINGS, "English") + "\nYour X-ray is normal."
    v1 = verify_xray_explanation(session, bad_normal, SAMPLE_FINDINGS, "English")
    assert v1.banned_claim_found is True
    assert not v1.passed

    # 2. Extra unlisted finding (pneumothorax)
    bad_extra = render_xray_safe_template(SAMPLE_FINDINGS, "English") + "\nAlso check for pneumothorax."
    v2 = verify_xray_explanation(session, bad_extra, SAMPLE_FINDINGS, "English")
    assert v2.extra_finding_found is True
    assert not v2.passed

    # 3. Missing required header
    bad_hdr = render_xray_safe_template(SAMPLE_FINDINGS, "English").replace("SUMMARY", "OVERVIEW")
    v3 = verify_xray_explanation(session, bad_hdr, SAMPLE_FINDINGS, "English")
    assert v3.headers_ok is False
    assert not v3.passed

    # 4. Unexpected invented percentage/number
    bad_num = render_xray_safe_template(SAMPLE_FINDINGS, "English") + "\nRisk is 97 percent."
    v4 = verify_xray_explanation(session, bad_num, SAMPLE_FINDINGS, "English")
    assert v4.numbers_ok is False
    assert not v4.passed


def test_xray_pipeline_persists_db_and_falls_back_after_3_bad_llm_outputs():
    session = _make_session()
    mv = register_model_version(
        session,
        architecture="densenet121",
        data_used="CheXpert-small + CheXphoto",
        thresholds={"cardiomegaly": {"low": 0.3, "high": 0.7}},
        temperature=1.2,
    )

    calls = 0

    def bad_llm(_prompt: str):
        nonlocal calls
        calls += 1
        return ("Your X-ray is normal and you have pneumonia.", "mock", "bad-model")

    res = process_xray_study(
        session=session,
        image=_make_cxr_like_image(),
        predict_findings=lambda _img: SAMPLE_FINDINGS,
        model_version=mv,
        language="English",
        data_origin="synthetic",
        max_attempts=3,
        llm_call=bad_llm,
    )

    assert calls == 3
    assert res.final_status == "fallback_template"
    assert res.verification is not None and res.verification.passed
    assert FIXED_SAFETY_LINE in res.explanation_text

    studies = session.query(XrayStudy).all()
    img_findings = session.query(ImageFinding).all()
    assert len(studies) == 1
    assert studies[0].quality_status == "accepted"
    assert len(img_findings) == 3
