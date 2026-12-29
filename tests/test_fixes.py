"""Tests for targeted fixes: OCR PPBS/OGTT, LLM error sanitization/logging, templates, and NULL lab ranges."""

import logging

from core.db import create_db_engine, get_session_factory, init_db, seed_prototype_data
from core.llm import AllProvidersFailedError, generate_with_fallback
from core.models import ReportValue, TestCatalog
from core.ocr import find_unsupported_tests, parse_lab_values_from_text
from core.pipeline import LabInputItem, run_explanation_pipeline
from core.templates import build_safe_template
from sqlalchemy import select


def _make_session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    factory = get_session_factory(engine)
    session = factory()
    seed_prototype_data(session)
    return session


def test_ppbs_never_maps_to_ogtt_and_is_marked_unsupported():
    text = "PPBS (Postprandial Blood Sugar): 145 mg/dL\nFasting Plasma Glucose: 95 mg/dL"
    candidates = parse_lab_values_from_text(text)
    names = [c.test_name for c in candidates]
    assert "2-hour post-load glucose (OGTT)" not in names
    assert "Fasting plasma glucose" in names
    unsupported = find_unsupported_tests(text)
    assert "PPBS / Post-meal glucose" in unsupported


def test_llm_error_logging_redacts_api_keys(monkeypatch, caplog):
    session = _make_session()
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-gemini-key")

    def failing_caller(prompt: str, model_name: str, timeout: float) -> str:
        raise RuntimeError(
            "400 Client Error for url: https://generativelanguage.googleapis.com/v1beta/models/gemini:generateContent?key=super-secret-gemini-key"
        )

    with caplog.at_level(logging.WARNING, logger="core.llm"):
        try:
            generate_with_fallback(
                session,
                "test prompt",
                callers={"gemini": failing_caller, "groq": failing_caller, "openrouter": failing_caller},
            )
            assert False, "Expected AllProvidersFailedError"
        except AllProvidersFailedError as exc:
            assert "super-secret-gemini-key" not in str(exc)
            assert "[REDACTED]" in str(exc)

    assert "super-secret-gemini-key" not in caplog.text
    assert "[REDACTED]" in caplog.text


def test_template_normal_wording_and_plain_meaning():
    session = _make_session()
    fpg = session.scalar(select(TestCatalog).where(TestCatalog.name == "Fasting plasma glucose"))
    assert fpg is not None
    output = run_explanation_pipeline(
        session,
        [LabInputItem(test_id=fpg.test_id, value=90.0, unit="mg/dL")],
        callers={},
    )
    rendered = build_safe_template(output.findings, language="English")
    assert "Your value is in the normal range." in rendered
    assert fpg.plain_meaning_en in rendered


def test_lab_low_high_none_stores_null():
    session = _make_session()
    fpg = session.scalar(select(TestCatalog).where(TestCatalog.name == "Fasting plasma glucose"))
    assert fpg is not None
    output = run_explanation_pipeline(
        session,
        [LabInputItem(test_id=fpg.test_id, value=95.0, unit="mg/dL", lab_range_low=None, lab_range_high=None)],
        callers={},
    )
    rv = session.scalar(select(ReportValue).where(ReportValue.report_id == output.report.report_id))
    assert rv is not None
    assert rv.lab_range_low is None
    assert rv.lab_range_high is None
