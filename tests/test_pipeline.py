"""Tests for Tasks 7-9: end-to-end pipeline, retries, fallback template, and DB persistence."""

import pytest
from sqlalchemy import func, select

from core.db import create_db_engine, get_session_factory, init_db, seed_prototype_data
from core.models import Explanation, Finding, Report, ReportValue, TestCatalog, Verification
from core.pipeline import LabInputItem, run_explanation_pipeline


@pytest.fixture
def db_session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    SessionLocal = get_session_factory(engine)
    with SessionLocal() as session:
        seed_prototype_data(session)
        yield session


def test_pipeline_passes_and_persists_all_rows(db_session):
    fpg = db_session.scalar(select(TestCatalog).where(TestCatalog.name == "Fasting plasma glucose"))

    def good_llm(prompt: str, model_name: str, timeout: float) -> str:
        return (
            "SUMMARY:\nYour fasting plasma glucose is 132 mg/dL, which is high.\n"
            "EACH_TEST:\nFasting plasma glucose is 132 mg/dL (diabetes range).\n"
            "QUESTIONS_FOR_DOCTOR:\nWhat target should I aim for?\n"
            "WHEN_TO_SEEK_URGENT_HELP:\nSeek help if you feel dizzy or very unwell."
        )

    out = run_explanation_pipeline(
        db_session,
        [LabInputItem(test_id=fpg.test_id, value=132, unit="mg/dL")],
        language="English",
        callers={"gemini": good_llm},
    )

    assert out.verification.final_status == "pass"
    assert out.verification.attempts == 1
    assert out.explanation.provider == "gemini"
    assert db_session.scalar(select(func.count()).select_from(Report)) == 1
    assert db_session.scalar(select(func.count()).select_from(ReportValue)) == 1
    assert db_session.scalar(select(func.count()).select_from(Finding)) == 1
    assert db_session.scalar(select(func.count()).select_from(Explanation)) == 1
    assert db_session.scalar(select(func.count()).select_from(Verification)) == 1


def test_pipeline_retries_3_times_then_uses_safe_template(db_session):
    fpg = db_session.scalar(select(TestCatalog).where(TestCatalog.name == "Fasting plasma glucose"))
    calls = {"count": 0}

    def hallucinating_llm(prompt: str, model_name: str, timeout: float) -> str:
        calls["count"] += 1
        # Wrong number 999 -> fails verifier every time
        return (
            "SUMMARY:\nYour glucose is 999 mg/dL, which is high.\n"
            "EACH_TEST:\n999 mg/dL.\n"
            "QUESTIONS_FOR_DOCTOR:\nAsk doctor.\n"
            "WHEN_TO_SEEK_URGENT_HELP:\nIf unwell."
        )

    out = run_explanation_pipeline(
        db_session,
        [LabInputItem(test_id=fpg.test_id, value=132, unit="mg/dL")],
        language="Marathi",
        callers={"gemini": hallucinating_llm, "groq": hallucinating_llm, "openrouter": hallucinating_llm},
    )

    assert calls["count"] == 3
    assert out.verification.attempts == 3
    assert out.verification.final_status == "fallback_template"
    assert out.explanation.provider == "template"
    assert "132" in out.explanation.text_body
