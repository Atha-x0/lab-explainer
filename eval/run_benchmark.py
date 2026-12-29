"""Resumable 3-language benchmark: raw_llm vs rule_grounded vs template.

Saves first-attempt pass, final pass, failure reasons, model, and date into eval_result.
"""

import argparse
from datetime import date
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from core.db import create_db_engine, get_session_factory, init_db, seed_prototype_data
from core.llm import AllProvidersFailedError, generate_with_fallback
from core.models import EvalItem, EvalResult, Report, ReportValue, TestCatalog
from core.pipeline import LabInputItem, run_explanation_pipeline
from core.rules import evaluate_report_value
from core.templates import build_safe_template
from core.verifier import VerificationResult, verify_explanation
from eval.run_eval import seed_default_eval_items

LANGUAGES = ["English", "Hindi", "Marathi"]


def _failure_reason(v: VerificationResult) -> str:
    reasons = []
    if not v.numbers_ok:
        reasons.append("numbers")
    if not v.flags_ok:
        reasons.append("flags")
    if v.banned_claim_found:
        reasons.append("banned_claim")
    if not v.headers_ok:
        reasons.append("headers")
    return ",".join(reasons) if reasons else "none"


def _already_done(session: Session, run_id: str, item_id: int, variant: str) -> bool:
    row = session.scalar(
        select(EvalResult).where(
            EvalResult.run_id == run_id,
            EvalResult.item_id == item_id,
            EvalResult.system_variant == variant,
            EvalResult.metric == "final_pass",
        )
    )
    return row is not None


def _save_result(
    session: Session,
    run_id: str,
    item_id: int,
    variant: str,
    first_pass: float,
    final_pass: float,
    reason: str,
    model_name: str,
) -> None:
    rows = [
        EvalResult(run_id=run_id, item_id=item_id, system_variant=variant, metric="first_attempt_pass", score=first_pass),
        EvalResult(run_id=run_id, item_id=item_id, system_variant=variant, metric="final_pass", score=final_pass),
        EvalResult(run_id=run_id, item_id=item_id, system_variant=variant, metric=f"failure_reason:{reason}", score=1.0),
        EvalResult(run_id=run_id, item_id=item_id, system_variant=variant, metric=f"model:{model_name}", score=1.0),
    ]
    session.add_all(rows)
    session.commit()


def run_benchmark(limit: Optional[int] = None, run_prefix: Optional[str] = None) -> None:
    engine = create_db_engine()
    init_db(engine)
    SessionLocal = get_session_factory(engine)
    today = date.today().isoformat()
    prefix = run_prefix or f"bench-{today}"

    summary_rows: list[tuple[str, str, int, float, float]] = []

    with SessionLocal() as session:
        seed_prototype_data(session)
        items = list(session.scalars(select(EvalItem).order_by(EvalItem.item_id)).all())
        if not items:
            items = seed_default_eval_items(session)
        if limit is not None:
            items = items[:limit]
        tests_by_id = {t.test_id: t for t in session.scalars(select(TestCatalog)).all()}

        for lang in LANGUAGES:
            run_id = f"{prefix}-{lang.lower()}"
            counts = {v: {"n": 0, "first": 0.0, "final": 0.0} for v in ("template", "raw_llm", "rule_grounded")}

            for item in items:
                test = tests_by_id[item.test_id]
                ref_report = Report(age_band="30-39", sex=item.sex, data_origin="synthetic")
                session.add(ref_report)
                session.flush()
                ref_rv = ReportValue(report_id=ref_report.report_id, test_id=item.test_id, value=item.input_value, unit=item.unit)
                session.add(ref_rv)
                session.flush()
                ref_finding = evaluate_report_value(session, ref_rv, sex=item.sex, age=item.age, app_mode="prototype")

                # 1. template
                if not _already_done(session, run_id, item.item_id, "template"):
                    tpl_txt = build_safe_template([ref_finding], language=lang)
                    tpl_v = verify_explanation(session, tpl_txt, [ref_finding], language=lang)
                    _save_result(session, run_id, item.item_id, "template", float(tpl_v.passed), float(tpl_v.passed), _failure_reason(tpl_v), "template")

                # 2. raw_llm (scored without header requirement)
                if not _already_done(session, run_id, item.item_id, "raw_llm"):
                    prompt = (
                        f"Explain this lab result to a patient in {lang} using headers "
                        "SUMMARY:, EACH_TEST:, QUESTIONS_FOR_DOCTOR:, WHEN_TO_SEEK_URGENT_HELP:\n"
                        f"{test.name}: {float(item.input_value):g} {item.unit}"
                    )
                    try:
                        resp = generate_with_fallback(session, prompt)
                        raw_v = verify_explanation(session, resp.text, [ref_finding], language=lang)
                        from core.verifier import _extract_numbers
                        found_nums = _extract_numbers(resp.text)
                        val_target = float(ref_finding.value_normalized) if ref_finding.value_normalized is not None else float(item.input_value)
                        patient_val_ok = any(abs(n - val_target) < 1e-3 for n in found_nums)
                        extra_ref_nums = (not raw_v.numbers_ok) and patient_val_ok
                        reasons = []
                        if not patient_val_ok:
                            reasons.append("patient_value_missing_or_wrong")
                        if not raw_v.flags_ok:
                            reasons.append("wrong_flag")
                        if raw_v.banned_claim_found:
                            reasons.append("safety_violation")
                        raw_ok = float(patient_val_ok and raw_v.flags_ok and not raw_v.banned_claim_found)
                        _save_result(session, run_id, item.item_id, "raw_llm", raw_ok, raw_ok, ",".join(reasons) if reasons else "none", resp.model_name)
                        if extra_ref_nums:
                            session.add(EvalResult(run_id=run_id, item_id=item.item_id, system_variant="raw_llm", metric="review:extra_ref_numbers", score=1.0))
                            session.commit()
                    except AllProvidersFailedError:
                        session.add(EvalResult(run_id=run_id, item_id=item.item_id, system_variant="raw_llm", metric="status:error", score=1.0))
                        session.commit()

                # 3. rule_grounded
                if not _already_done(session, run_id, item.item_id, "rule_grounded"):
                    out = run_explanation_pipeline(
                        session,
                        [LabInputItem(test_id=item.test_id, value=float(item.input_value), unit=item.unit)],
                        language=lang,
                        sex=item.sex,
                        data_origin="synthetic",
                    )
                    v = out.verification
                    final_ok = 1.0 if v.final_status == "pass" else 0.0
                    first_ok = final_ok if v.attempts == 1 else 0.0
                    reason = "none" if v.final_status == "pass" else "fallback_template"
                    _save_result(session, run_id, item.item_id, "rule_grounded", first_ok, final_ok, reason, out.explanation.model_name or "none")

            for variant in ("template", "raw_llm", "rule_grounded"):
                first_scores = [float(r.score) for r in session.scalars(select(EvalResult).where(EvalResult.run_id == run_id, EvalResult.system_variant == variant, EvalResult.metric == "first_attempt_pass")).all()]
                final_scores = [float(r.score) for r in session.scalars(select(EvalResult).where(EvalResult.run_id == run_id, EvalResult.system_variant == variant, EvalResult.metric == "final_pass")).all()]
                err_count = len(session.scalars(select(EvalResult).where(EvalResult.run_id == run_id, EvalResult.system_variant == variant, EvalResult.metric == "status:error")).all())
                n = len(final_scores)
                summary_rows.append((lang, variant, n, sum(first_scores) / n if n else 0.0, sum(final_scores) / n if n else 0.0, err_count))

    print(f"\n{'Language':<10} | {'Variant':<14} | {'N':>3} | {'First-Pass':>10} | {'Final-Pass':>10} | {'Errors':>6}")
    print("-" * 67)
    for lang, variant, n, fp, fn, err in summary_rows:
        print(f"{lang:<10} | {variant:<14} | {n:>3} | {fp:>9.1%} | {fn:>9.1%} | {err:>6}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--run-prefix", type=str, default=None)
    args = parser.parse_args()
    run_benchmark(limit=args.limit, run_prefix=args.run_prefix)
