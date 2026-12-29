"""End-to-end lab report explanation pipeline (Tasks 7-9)."""

import logging
from dataclasses import dataclass
from datetime import date
from typing import Optional, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from core.llm import AllProvidersFailedError, ProviderCaller, generate_with_fallback
from core.models import Explanation, Finding, Report, ReportValue, Verification, VerifierLexicon
from core.prompt import PROMPT_VERSION, build_prompt, parse_sections
from core.rules import evaluate_report_value
from core.templates import build_safe_template
from core.verifier import VerificationResult, verify_explanation

MAX_VERIFIER_ATTEMPTS = 3


@dataclass
class LabInputItem:
    test_id: int
    value: float
    unit: str
    lab_range_low: Optional[float] = None
    lab_range_high: Optional[float] = None


@dataclass
class PipelineOutput:
    report: Report
    findings: list[Finding]
    explanation: Explanation
    verification: Verification
    sections: dict[str, str]


def _age_band_to_age(age_band: str) -> int:
    """Convert an age band string (e.g. '30-39', '60+') into a representative integer age."""
    band = (age_band or "").strip()
    if "-" in band:
        parts = band.split("-", 1)
        try:
            return (int(parts[0]) + int(parts[1])) // 2
        except ValueError:
            return 35
    if band.endswith("+"):
        try:
            return int(band[:-1])
        except ValueError:
            return 65
    try:
        return int(band)
    except ValueError:
        return 35


def run_explanation_pipeline(
    session: Session,
    items: Sequence[LabInputItem],
    *,
    language: str = "English",
    age_band: str = "30-39",
    sex: str = "any",
    data_origin: str = "synthetic",
    anon_user_id: Optional[str] = None,
    report_date: Optional[date] = None,
    app_mode: Optional[str] = None,
    callers: Optional[dict[str, ProviderCaller]] = None,
) -> PipelineOutput:
    """Run rule engine -> grounded LLM (max 3 attempts) -> verifier -> DB persistence."""
    if not items:
        raise ValueError("At least one lab value is required.")

    report = Report(
        anon_user_id=anon_user_id,
        report_date=report_date or date.today(),
        age_band=age_band,
        sex=sex,
        data_origin=data_origin,
    )
    session.add(report)
    session.flush()

    age_int = _age_band_to_age(age_band)
    findings: list[Finding] = []
    for item in items:
        rv = ReportValue(
            report_id=report.report_id,
            test_id=item.test_id,
            value=item.value,
            unit=item.unit,
            lab_range_low=item.lab_range_low,
            lab_range_high=item.lab_range_high,
        )
        session.add(rv)
        session.flush()

        finding = evaluate_report_value(
            session,
            rv,
            sex=sex,
            age=age_int,
            app_mode=app_mode,
        )
        findings.append(finding)

    lang_key = language.strip().lower()
    flag_words: dict[str, str] = {}
    for f in findings:
        if f.flag and f.flag not in flag_words:
            lex = session.scalar(
                select(VerifierLexicon).where(
                    VerifierLexicon.language == lang_key,
                    VerifierLexicon.entry_type == f"flag_{f.flag}",
                )
            )
            if lex is not None:
                flag_words[f.flag] = lex.phrase
    prompt = build_prompt(findings, language=language, flag_words=flag_words or None)

    attempts = 0
    chosen_text = ""
    chosen_provider = "template"
    chosen_model = "safe_template"
    final_status = "fallback_template"
    last_verif: Optional[VerificationResult] = None

    for attempt in range(1, MAX_VERIFIER_ATTEMPTS + 1):
        attempts = attempt
        try:
            llm_resp = generate_with_fallback(session, prompt, callers=callers)
        except AllProvidersFailedError as exc:
            logging.getLogger(__name__).warning("All LLM providers failed, using fallback template: %s", exc)
            break

        verif = verify_explanation(session, llm_resp.text, findings, language=language)
        last_verif = verif
        logging.getLogger(__name__).warning(
            "Attempt %d (%s, %s/%s): finish_reason=%s, usage=%s, len=%d, passed=%s, reasons=%s",
            attempt,
            language,
            llm_resp.provider,
            llm_resp.model_name,
            llm_resp.finish_reason,
            llm_resp.usage,
            len(llm_resp.text),
            verif.passed,
            verif.reasons,
        )
        if verif.passed:
            chosen_text = llm_resp.text
            chosen_provider = llm_resp.provider
            chosen_model = llm_resp.model_name
            final_status = "pass"
            break
        logging.getLogger(__name__).warning(
            "Rejected attempt %d (%s, %s/%s): reasons=%s | text=%s",
            attempt,
            language,
            llm_resp.provider,
            llm_resp.model_name,
            verif.reasons,
            llm_resp.text,
        )

    if final_status != "pass":
        chosen_text = build_safe_template(findings, language=language)
        last_verif = verify_explanation(session, chosen_text, findings, language=language)

    sections = parse_sections(chosen_text)
    explanation = Explanation(
        report_id=report.report_id,
        language=language,
        provider=chosen_provider,
        model_name=chosen_model,
        prompt_version=PROMPT_VERSION,
        text_body=chosen_text,
        questions_for_doctor=sections.get("QUESTIONS_FOR_DOCTOR", ""),
    )
    session.add(explanation)
    session.flush()

    assert last_verif is not None
    verification = Verification(
        explanation_id=explanation.explanation_id,
        numbers_ok=last_verif.numbers_ok,
        flags_ok=last_verif.flags_ok,
        banned_claim_found=last_verif.banned_claim_found,
        headers_ok=last_verif.headers_ok,
        attempts=attempts,
        final_status=final_status,
    )
    session.add(verification)
    session.commit()

    return PipelineOutput(
        report=report,
        findings=findings,
        explanation=explanation,
        verification=verification,
        sections=sections,
    )
