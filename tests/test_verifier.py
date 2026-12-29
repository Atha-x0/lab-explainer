"""Tests for Task 6: Verifier and safe fallback template."""

import pytest
from sqlalchemy import select

from core.db import create_db_engine, get_session_factory, init_db, seed_prototype_data
from core.models import Report, ReportValue, TestCatalog
from core.rules import evaluate_report_value
from core.templates import build_safe_template
from core.verifier import verify_explanation


@pytest.fixture
def sample_findings():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    SessionLocal = get_session_factory(engine)
    with SessionLocal() as session:
        seed_prototype_data(session)
        fpg = session.scalar(select(TestCatalog).where(TestCatalog.name == "Fasting plasma glucose"))
        report = Report(age_band="40-49", sex="any", data_origin="synthetic")
        session.add(report)
        session.flush()
        rv = ReportValue(report_id=report.report_id, test_id=fpg.test_id, value=132, unit="mg/dL")
        session.add(rv)
        session.flush()
        finding = evaluate_report_value(session, rv, app_mode="prototype")
        yield session, [finding]


def test_valid_explanation_passes(sample_findings):
    session, findings = sample_findings
    valid_text = (
        "SUMMARY:\nYour fasting plasma glucose is 132 mg/dL, which is high.\n"
        "EACH_TEST:\nFasting plasma glucose is 132 mg/dL and is in the diabetes range.\n"
        "QUESTIONS_FOR_DOCTOR:\nWhat should my next steps be?\n"
        "WHEN_TO_SEEK_URGENT_HELP:\nContact a doctor if you feel unwell."
    )
    res = verify_explanation(session, valid_text, findings, language="English")
    assert res.passed is True


def test_wrong_number_fails(sample_findings):
    session, findings = sample_findings
    bad_text = (
        "SUMMARY:\nYour fasting plasma glucose is 145 mg/dL, which is high.\n"
        "EACH_TEST:\nValue is 145 mg/dL.\n"
        "QUESTIONS_FOR_DOCTOR:\nAsk your doctor.\n"
        "WHEN_TO_SEEK_URGENT_HELP:\nIf unwell."
    )
    res = verify_explanation(session, bad_text, findings, language="English")
    assert res.passed is False
    assert res.numbers_ok is False


def test_banned_diagnosis_fails(sample_findings):
    session, findings = sample_findings
    bad_text = (
        "SUMMARY:\nYou have diabetes because your glucose is 132 mg/dL (high).\n"
        "EACH_TEST:\nFasting glucose is 132 mg/dL.\n"
        "QUESTIONS_FOR_DOCTOR:\nAsk your doctor.\n"
        "WHEN_TO_SEEK_URGENT_HELP:\nIf unwell."
    )
    res = verify_explanation(session, bad_text, findings, language="English")
    assert res.passed is False
    assert res.banned_claim_found is True


def test_missing_header_fails(sample_findings):
    session, findings = sample_findings
    bad_text = (
        "SUMMARY:\nYour glucose is 132 mg/dL, which is high.\n"
        "EACH_TEST:\nFasting glucose is 132 mg/dL."
    )
    res = verify_explanation(session, bad_text, findings, language="English")
    assert res.passed is False
    assert res.headers_ok is False


def test_safe_templates_pass_verifier_in_all_languages(sample_findings):
    session, findings = sample_findings
    for lang in ("English", "Hindi", "Marathi"):
        tpl = build_safe_template(findings, language=lang)
        res = verify_explanation(session, tpl, findings, language=lang)
        assert res.passed is True, f"Template failed for {lang}: {res.reasons}"


def test_verifier_allows_number_only_inside_plain_meaning_en():
    from sqlalchemy import create_engine, select
    from core.db import get_session_factory, init_db, seed_prototype_data
    from core.models import ReportValue, TestCatalog
    from core.rules import evaluate_report_value
    from core.verifier import verify_explanation

    eng = create_engine("sqlite:///:memory:")
    init_db(eng)
    SessionLocal = get_session_factory(eng)
    with SessionLocal() as s:
        seed_prototype_data(s)
        gluc = s.scalar(select(TestCatalog).where(TestCatalog.name.ilike("%glucose%")))
        gluc.plain_meaning_en = "Blood sugar level after fasting for at least 8 hours."
        s.commit()

        rv = ReportValue(report_id=1, test_id=gluc.test_id, value=88, unit="mg/dL")
        f = evaluate_report_value(s, rv, sex="any", age=35)
        f.test = gluc

        ok_text = (
            "SUMMARY:\nYour value is 88 mg/dL (normal).\n\n"
            "EACH_TEST:\n- Fasting plasma glucose: 88 mg/dL (normal). "
            "Blood sugar level after fasting for at least 8 hours.\n\n"
            "QUESTIONS_FOR_DOCTOR:\n- Any follow-up?\n\n"
            "WHEN_TO_SEEK_URGENT_HELP:\n- If unwell."
        )
        assert verify_explanation(s, ok_text, [f], language="English").numbers_ok is True

        bad_text = ok_text.replace("Your value is 88 mg/dL", "Your value is 88 mg/dL, repeat in 8 days")
        assert verify_explanation(s, bad_text, [f], language="English").numbers_ok is False
