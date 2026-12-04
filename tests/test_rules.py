"""Tests for Task 3: Rule Engine boundary values, lab ranges, and status filtering."""

import pytest
from sqlalchemy import select

from core.db import create_db_engine, get_session_factory, init_db, seed_prototype_data
from core.models import Report, ReportValue, TestCatalog
from core.rules import evaluate_report_value


@pytest.fixture
def db_session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    SessionLocal = get_session_factory(engine)
    with SessionLocal() as session:
        seed_prototype_data(session)
        yield session


@pytest.mark.parametrize(
    "value,expected_flag,expected_category",
    [
        (99.0, "normal", "normal range"),
        (100.0, "high", "prediabetes range"),
        (125.0, "high", "prediabetes range"),
        (126.0, "high", "diabetes range"),
    ],
)
def test_fasting_glucose_boundaries(db_session, value, expected_flag, expected_category):
    fpg = db_session.scalar(select(TestCatalog).where(TestCatalog.name == "Fasting plasma glucose"))
    report = Report(age_band="30-39", sex="any", data_origin="synthetic")
    db_session.add(report)
    db_session.flush()

    rv = ReportValue(report_id=report.report_id, test_id=fpg.test_id, value=value, unit="mg/dL")
    db_session.add(rv)
    db_session.flush()

    finding = evaluate_report_value(db_session, rv, app_mode="prototype")
    assert finding.flag == expected_flag
    assert finding.category_label == expected_category
    assert finding.rule_id_used is not None


@pytest.mark.parametrize(
    "value,expected_flag,expected_category",
    [
        (5.6, "normal", "normal range"),
        (5.7, "high", "prediabetes range"),
        (6.4, "high", "prediabetes range"),
        (6.5, "high", "diabetes range"),
    ],
)
def test_hba1c_boundaries(db_session, value, expected_flag, expected_category):
    hba1c = db_session.scalar(select(TestCatalog).where(TestCatalog.name == "HbA1c"))
    report = Report(age_band="30-39", sex="any", data_origin="synthetic")
    db_session.add(report)
    db_session.flush()

    rv = ReportValue(report_id=report.report_id, test_id=hba1c.test_id, value=value, unit="%")
    db_session.add(rv)
    db_session.flush()

    finding = evaluate_report_value(db_session, rv, app_mode="prototype")
    assert finding.flag == expected_flag
    assert finding.category_label == expected_category


def test_lab_printed_range_comparison(db_session):
    fpg = db_session.scalar(select(TestCatalog).where(TestCatalog.name == "Fasting plasma glucose"))
    report = Report(age_band="30-39", sex="any", data_origin="synthetic")
    db_session.add(report)
    db_session.flush()

    # Value 105 is prediabetes by ADA rule, but 'normal' if a lab printed 70-110
    rv = ReportValue(
        report_id=report.report_id,
        test_id=fpg.test_id,
        value=105.0,
        unit="mg/dL",
        lab_range_low=70.0,
        lab_range_high=110.0,
    )
    db_session.add(rv)
    db_session.flush()

    finding = evaluate_report_value(db_session, rv, app_mode="prototype")
    assert finding.flag == "high"
    assert finding.used_lab_range is True
    assert finding.lab_range_flag == "normal"


def test_research_mode_ignores_draft_rules(db_session):
    fpg = db_session.scalar(select(TestCatalog).where(TestCatalog.name == "Fasting plasma glucose"))
    report = Report(age_band="30-39", sex="any", data_origin="synthetic")
    db_session.add(report)
    db_session.flush()

    rv = ReportValue(report_id=report.report_id, test_id=fpg.test_id, value=110.0, unit="mg/dL")
    db_session.add(rv)
    db_session.flush()

    finding = evaluate_report_value(db_session, rv, app_mode="research")
    assert finding.flag == "unknown"
    assert finding.rule_id_used is None
