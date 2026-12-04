"""Tests for Scope #2: conservative LFT range-based rules."""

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
    "test_name,value,unit,expected_flag",
    [
        ("SGPT (ALT)", 35.0, "U/L", "normal"),
        ("SGPT (ALT)", 56.0, "U/L", "high"),
        ("SGOT (AST)", 39.0, "U/L", "normal"),
        ("SGOT (AST)", 45.0, "U/L", "high"),
        ("ALP", 30.0, "U/L", "low"),
        ("ALP", 100.0, "U/L", "normal"),
        ("ALP", 160.0, "U/L", "high"),
        ("Total Bilirubin", 0.9, "mg/dL", "normal"),
        ("Total Bilirubin", 1.8, "mg/dL", "high"),
    ],
)
def test_lft_conservative_ranges(db_session, test_name, value, unit, expected_flag):
    test = db_session.scalar(select(TestCatalog).where(TestCatalog.name == test_name))
    assert test is not None

    report = Report(age_band="30-39", sex="any", data_origin="synthetic")
    db_session.add(report)
    db_session.flush()

    rv = ReportValue(report_id=report.report_id, test_id=test.test_id, value=value, unit=unit)
    db_session.add(rv)
    db_session.flush()

    finding = evaluate_report_value(db_session, rv, age=35, app_mode="prototype")
    assert finding.flag == expected_flag
