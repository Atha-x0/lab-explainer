"""Tests for Task 2: unit conversion (mg/dL <-> mmol/L)."""

import pytest
from sqlalchemy import select

from core.db import create_db_engine, get_session_factory, init_db, seed_prototype_data
from core.models import TestCatalog
from core.units import UnknownUnitError, convert_to_canonical, convert_unit


@pytest.fixture
def db_session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    SessionLocal = get_session_factory(engine)
    with SessionLocal() as session:
        seed_prototype_data(session)
        yield session


def test_identity_conversion(db_session):
    fpg = db_session.scalar(select(TestCatalog).where(TestCatalog.name == "Fasting plasma glucose"))
    val, unit = convert_to_canonical(db_session, fpg.test_id, 110.0, "mg/dL")
    assert val == 110.0
    assert unit == "mg/dL"


def test_mmol_to_mgdl_and_back(db_session):
    fpg = db_session.scalar(select(TestCatalog).where(TestCatalog.name == "Fasting plasma glucose"))
    # 7.0 mmol/L ~ 126.13 mg/dL
    mg_val, unit = convert_to_canonical(db_session, fpg.test_id, 7.0, "mmol/L")
    assert unit == "mg/dL"
    assert mg_val == pytest.approx(126.1274, rel=1e-3)

    # Convert back to mmol/L
    mmol_val = convert_unit(db_session, fpg.test_id, mg_val, "mg/dL", "mmol/L")
    assert mmol_val == pytest.approx(7.0, rel=1e-2)


def test_unknown_unit_raises(db_session):
    fpg = db_session.scalar(select(TestCatalog).where(TestCatalog.name == "Fasting plasma glucose"))
    with pytest.raises(UnknownUnitError):
        convert_to_canonical(db_session, fpg.test_id, 100.0, "g/L")
