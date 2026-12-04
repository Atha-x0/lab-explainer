"""Tests for Task 1: database schema creation and prototype seeding."""

from sqlalchemy import func, select

from core.db import create_db_engine, get_session_factory, init_db, seed_prototype_data
from core.models import LLMConfig, Rule, TestCatalog, UnitConversion, VerifierLexicon


def test_schema_and_seed_idempotent():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    SessionLocal = get_session_factory(engine)

    with SessionLocal() as session:
        seed_prototype_data(session)
        # Calling a second time must be idempotent
        seed_prototype_data(session)

        assert session.scalar(select(func.count()).select_from(TestCatalog)) == 8
        assert session.scalar(select(func.count()).select_from(UnitConversion)) == 4
        assert session.scalar(select(func.count()).select_from(Rule)) == 20
        assert session.scalar(select(func.count()).select_from(LLMConfig)) == 4
        assert session.scalar(select(func.count()).select_from(VerifierLexicon)) > 0

        # Verify all seeded rules start in 'draft' status
        statuses = set(session.scalars(select(Rule.status)).all())
        assert statuses == {"draft"}
