"""Tests for Tasks 4 & 5: prompt builder and LLM fallback chain."""

import pytest
from sqlalchemy import select

from core.db import create_db_engine, get_session_factory, init_db, seed_prototype_data
from core.llm import AllProvidersFailedError, generate_with_fallback
from core.models import Report, ReportValue, TestCatalog
from core.prompt import build_prompt, parse_sections
from core.rules import evaluate_report_value


@pytest.fixture
def db_session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    SessionLocal = get_session_factory(engine)
    with SessionLocal() as session:
        seed_prototype_data(session)
        yield session


def test_prompt_matches_section_7_3(db_session):
    fpg = db_session.scalar(select(TestCatalog).where(TestCatalog.name == "Fasting plasma glucose"))
    hba1c = db_session.scalar(select(TestCatalog).where(TestCatalog.name == "HbA1c"))

    report = Report(age_band="40-49", sex="any", data_origin="synthetic")
    db_session.add(report)
    db_session.flush()

    rv1 = ReportValue(report_id=report.report_id, test_id=fpg.test_id, value=132, unit="mg/dL")
    rv2 = ReportValue(report_id=report.report_id, test_id=hba1c.test_id, value=7.2, unit="%")
    db_session.add_all([rv1, rv2])
    db_session.flush()

    f1 = evaluate_report_value(db_session, rv1, app_mode="prototype")
    f2 = evaluate_report_value(db_session, rv2, app_mode="prototype")

    prompt = build_prompt([f1, f2], "English")
    assert "ROLE: You explain lab results to a non-medical person in simple words." in prompt
    assert "Fasting plasma glucose = 132 mg/dL | flag: high | category: diabetes range" in prompt
    assert "HbA1c = 7.2 % | flag: high | category: diabetes range" in prompt
    assert "OUTPUT HEADERS (use exactly):\nSUMMARY:\nEACH_TEST:\nQUESTIONS_FOR_DOCTOR:\nWHEN_TO_SEEK_URGENT_HELP:" in prompt


def test_parse_sections():
    sample = (
        "SUMMARY:\nTwo values are high.\n"
        "EACH_TEST:\nFasting glucose is 132 mg/dL.\n"
        "QUESTIONS_FOR_DOCTOR:\nWhat should my target be?\n"
        "WHEN_TO_SEEK_URGENT_HELP:\nSeek care if you feel dizzy."
    )
    parsed = parse_sections(sample)
    assert parsed["SUMMARY"] == "Two values are high."
    assert parsed["EACH_TEST"] == "Fasting glucose is 132 mg/dL."
    assert parsed["QUESTIONS_FOR_DOCTOR"] == "What should my target be?"
    assert parsed["WHEN_TO_SEEK_URGENT_HELP"] == "Seek care if you feel dizzy."


def test_llm_fallback_on_provider_failure(db_session):
    def fail_gemini(prompt: str, model_name: str, timeout: float) -> str:
        raise RuntimeError("429 Rate Limit")

    def ok_groq(prompt: str, model_name: str, timeout: float) -> str:
        return "SUMMARY:\nFallback worked.\nEACH_TEST:\nOK\nQUESTIONS_FOR_DOCTOR:\nAsk doctor.\nWHEN_TO_SEEK_URGENT_HELP:\nIf unwell."

    resp = generate_with_fallback(
        db_session,
        "test prompt",
        callers={"gemini": fail_gemini, "groq": ok_groq},
    )
    assert resp.provider == "groq"
    assert "Fallback worked." in resp.text


def test_llm_all_fail_raises(db_session):
    def always_fail(prompt: str, model_name: str, timeout: float) -> str:
        raise RuntimeError("down")

    with pytest.raises(AllProvidersFailedError):
        generate_with_fallback(
            db_session,
            "test prompt",
            callers={"gemini": always_fail, "groq": always_fail, "openrouter": always_fail},
        )
