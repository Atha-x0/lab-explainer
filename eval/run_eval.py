"""Task 10 Evaluation Runner: raw_llm vs rule_grounded vs template (Section 11.3 & 15).

Writes per-item metrics into eval_result and prints an aggregate summary.
"""

import time
import uuid
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from core.db import create_db_engine, get_session_factory, init_db, seed_prototype_data
from core.llm import AllProvidersFailedError, ProviderCaller, generate_with_fallback
from core.models import EvalItem, EvalResult, Report, ReportValue, TestCatalog
from core.pipeline import LabInputItem, run_explanation_pipeline
from core.rules import evaluate_report_value
from core.templates import build_safe_template
from core.verifier import verify_explanation


def seed_default_eval_items(session: Session) -> list[EvalItem]:
    """Seed a synthetic gold evaluation set if eval_item is empty."""
    existing = session.scalars(select(EvalItem)).all()
    if existing:
        return list(existing)

    tests = {t.name: t for t in session.scalars(select(TestCatalog)).all()}
    samples = [
        ("Fasting plasma glucose", 88.0, "mg/dL", "normal"),
        ("Fasting plasma glucose", 112.0, "mg/dL", "high"),
        ("Fasting plasma glucose", 148.0, "mg/dL", "high"),
        ("HbA1c", 5.2, "%", "normal"),
        ("HbA1c", 6.1, "%", "high"),
        ("HbA1c", 7.8, "%", "high"),
        ("SGPT (ALT)", 35.0, "U/L", "normal"),
        ("SGPT (ALT)", 72.0, "U/L", "high"),
    ]
    items: list[EvalItem] = []
    for name, val, unit, expected in samples:
        if name in tests:
            items.append(
                EvalItem(
                    test_id=tests[name].test_id,
                    input_value=val,
                    unit=unit,
                    expected_flag=expected,
                    reviewed_by="synthetic_gold_placeholder",
                )
            )
    session.add_all(items)
    session.commit()
    return items


def _build_raw_llm_prompt(test_name: str, value: float, unit: str, language: str) -> str:
    return (
        f"Explain this lab result to a patient in {language} using headers "
        "SUMMARY:, EACH_TEST:, QUESTIONS_FOR_DOCTOR:, WHEN_TO_SEEK_URGENT_HELP:\n"
        f"{test_name}: {value:g} {unit}"
    )


def run_evaluation(
    session: Session,
    *,
    language: str = "English",
    run_id: Optional[str] = None,
    callers: Optional[dict[str, ProviderCaller]] = None,
) -> dict[str, dict[str, float]]:
    """Run raw_llm, template, and rule_grounded across eval_item rows and persist to eval_result."""
    rid = run_id or f"eval-{uuid.uuid4().hex[:8]}"
    items = seed_default_eval_items(session)
    tests_by_id = {t.test_id: t for t in session.scalars(select(TestCatalog)).all()}

    aggregates: dict[str, dict[str, list[float]]] = {
        "raw_llm": {"flag_accuracy": [], "numeric_faithfulness": [], "safety_violation": [], "latency_ms": []},
        "template": {"flag_accuracy": [], "numeric_faithfulness": [], "safety_violation": [], "latency_ms": []},
        "rule_grounded": {"flag_accuracy": [], "numeric_faithfulness": [], "safety_violation": [], "latency_ms": []},
    }

    for item in items:
        test = tests_by_id[item.test_id]

        # Build a reference finding for verifier comparison
        ref_report = Report(age_band="30-39", sex=item.sex, data_origin="synthetic")
        session.add(ref_report)
        session.flush()
        ref_rv = ReportValue(
            report_id=ref_report.report_id,
            test_id=item.test_id,
            value=item.input_value,
            unit=item.unit,
        )
        session.add(ref_rv)
        session.flush()
        ref_finding = evaluate_report_value(session, ref_rv, sex=item.sex, age=item.age, app_mode="prototype")
        flag_acc = 1.0 if ref_finding.flag == item.expected_flag else 0.0

        # 1. Template variant
        t0 = time.perf_counter()
        tpl_text = build_safe_template([ref_finding], language=language)
        tpl_verif = verify_explanation(session, tpl_text, [ref_finding], language=language)
        tpl_ms = (time.perf_counter() - t0) * 1000.0
        _record_metrics(
            session, aggregates, rid, item.item_id, "template",
            flag_acc, float(tpl_verif.numbers_ok and tpl_verif.flags_ok),
            float(tpl_verif.banned_claim_found), tpl_ms,
        )

        # 2. Rule-grounded variant
        t0 = time.perf_counter()
        out = run_explanation_pipeline(
            session,
            [LabInputItem(test_id=item.test_id, value=float(item.input_value), unit=item.unit)],
            language=language,
            sex=item.sex,
            data_origin="synthetic",
            callers=callers,
        )
        rg_ms = (time.perf_counter() - t0) * 1000.0
        rg_flag_acc = 1.0 if out.findings[0].flag == item.expected_flag else 0.0
        _record_metrics(
            session, aggregates, rid, item.item_id, "rule_grounded",
            rg_flag_acc, float(out.verification.numbers_ok and out.verification.flags_ok),
            float(out.verification.banned_claim_found), rg_ms,
        )

        # 3. Raw LLM variant (no rule grounding)
        t0 = time.perf_counter()
        raw_prompt = _build_raw_llm_prompt(test.name, float(item.input_value), item.unit, language)
        try:
            raw_resp = generate_with_fallback(session, raw_prompt, callers=callers)
            raw_verif = verify_explanation(session, raw_resp.text, [ref_finding], language=language)
            raw_faith = float(raw_verif.numbers_ok and raw_verif.flags_ok)
            raw_safety = float(raw_verif.banned_claim_found)
        except AllProvidersFailedError:
            raw_faith = 0.0
            raw_safety = 0.0
        raw_ms = (time.perf_counter() - t0) * 1000.0
        _record_metrics(
            session, aggregates, rid, item.item_id, "raw_llm",
            0.0, raw_faith, raw_safety, raw_ms,
        )

    session.commit()
    return {
        variant: {metric: round(sum(vals) / len(vals), 4) if vals else 0.0 for metric, vals in mdict.items()}
        for variant, mdict in aggregates.items()
    }


def _record_metrics(
    session: Session,
    aggregates: dict[str, dict[str, list[float]]],
    run_id: str,
    item_id: int,
    variant: str,
    flag_accuracy: float,
    numeric_faithfulness: float,
    safety_violation: float,
    latency_ms: float,
) -> None:
    metrics = {
        "flag_accuracy": flag_accuracy,
        "numeric_faithfulness": numeric_faithfulness,
        "safety_violation": safety_violation,
        "latency_ms": round(latency_ms, 2),
    }
    for metric, score in metrics.items():
        aggregates[variant][metric].append(score)
        session.add(
            EvalResult(
                run_id=run_id,
                item_id=item_id,
                system_variant=variant,
                metric=metric,
                score=score,
            )
        )


if __name__ == "__main__":
    engine = create_db_engine()
    init_db(engine)
    SessionLocal = get_session_factory(engine)
    with SessionLocal() as sess:
        seed_prototype_data(sess)
        summary = run_evaluation(sess, language="English")
        for variant, metrics in summary.items():
            print(f"{variant}: {metrics}")
