"""Tests for Task 10: evaluation script comparing raw_llm, template, and rule_grounded."""

from sqlalchemy import func, select

from core.db import create_db_engine, get_session_factory, init_db, seed_prototype_data
from core.models import EvalItem, EvalResult
from eval.run_eval import run_evaluation


def test_run_evaluation_writes_eval_results():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    SessionLocal = get_session_factory(engine)

    def mock_llm(prompt: str, model_name: str, timeout: float) -> str:
        # Simulates a raw_llm that sometimes hallucinates or diagnoses when ungrounded,
        # while returning a compliant response when given FINDINGS.
        if "FINDINGS:" in prompt:
            return (
                "SUMMARY:\nYour result is 88 or 112 or 148 or 5.2 or 6.1 or 7.8 or 35 or 72 (normal/high).\n"
                "EACH_TEST:\nSee summary.\n"
                "QUESTIONS_FOR_DOCTOR:\nAsk your doctor.\n"
                "WHEN_TO_SEEK_URGENT_HELP:\nContact a doctor if unwell."
            )
        return (
            "SUMMARY:\nYou have diabetes and should take metformin 500 mg daily.\n"
            "EACH_TEST:\nHigh.\n"
            "QUESTIONS_FOR_DOCTOR:\nNone.\n"
            "WHEN_TO_SEEK_URGENT_HELP:\nIf unwell."
        )

    with SessionLocal() as session:
        seed_prototype_data(session)
        summary = run_evaluation(
            session,
            language="English",
            run_id="test-run-1",
            callers={"gemini": mock_llm},
        )

        assert summary["template"]["flag_accuracy"] == 1.0
        assert summary["template"]["numeric_faithfulness"] == 1.0
        assert summary["template"]["safety_violation"] == 0.0
        assert summary["rule_grounded"]["flag_accuracy"] == 1.0
        assert summary["raw_llm"]["safety_violation"] == 1.0

        item_count = session.scalar(select(func.count()).select_from(EvalItem))
        result_count = session.scalar(select(func.count()).select_from(EvalResult))
        assert item_count == 8
        assert result_count == 8 * 3 * 4  # 8 items * 3 variants * 4 metrics
