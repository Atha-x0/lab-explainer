"""End-to-end Module 2 orchestration (never sends X-ray images to LLM APIs)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from PIL import Image
from sqlalchemy.orm import Session

from core.llm import generate_with_fallback
from core.models import Explanation, ImageFinding, ModelVersion, Verification, XrayStudy
from core.xray_explainer import (
    XrayFindingInput,
    XrayVerificationResult,
    build_xray_prompt,
    ensure_safety_line,
    render_xray_safe_template,
    verify_xray_explanation,
)
from ml.quality_gate import QualityCheckResult, check_xray_quality

XRAY_PROMPT_VERSION = "v3.0"


@dataclass
class XrayPipelineResult:
    quality: QualityCheckResult
    study_id: Optional[int]
    findings: list[XrayFindingInput]
    explanation_text: str
    verification: Optional[XrayVerificationResult]
    final_status: str  # rejected_quality | pass | fallback_template
    attempts: int
    provider: Optional[str] = None
    model_name: Optional[str] = None


def run_xray_explanation_pipeline(
    session: Session,
    findings: Sequence[XrayFindingInput],
    language: str = "English",
    max_attempts: int = 3,
    llm_call: Optional[Callable[[str], tuple[str, str, str]]] = None,
) -> tuple[str, XrayVerificationResult, str, int, Optional[str], Optional[str]]:
    """Generate and verify a grounded explanation from text-only X-ray finding rows.

    Returns (text_with_safety_line, verification, final_status, attempts, provider, model_name).
    """
    prompt = build_xray_prompt(findings, language=language)
    last_ver: Optional[XrayVerificationResult] = None
    attempts = 0

    for attempt in range(1, max_attempts + 1):
        attempts = attempt
        try:
            if llm_call is not None:
                text, provider, model_name = llm_call(prompt)
            else:
                result = generate_with_fallback(session, prompt)
                text, provider, model_name = result.text, result.provider, result.model_name
        except Exception:
            break

        ver = verify_xray_explanation(session, text, findings, language=language)
        last_ver = ver
        if ver.passed:
            return ensure_safety_line(text), ver, "pass", attempts, provider, model_name

    # Fallback to deterministic safe template after max_attempts or LLM outage
    safe_text = render_xray_safe_template(findings, language=language)
    safe_ver = verify_xray_explanation(session, safe_text, findings, language=language)
    return (
        ensure_safety_line(safe_text),
        safe_ver if last_ver is None else safe_ver,
        "fallback_template",
        max(attempts, 1),
        "template",
        "safe_template_v3",
    )


def register_model_version(
    session: Session,
    architecture: str,
    data_used: str,
    thresholds: dict[str, dict[str, float]],
    temperature: float = 1.0,
) -> ModelVersion:
    """Persist a model version entry with calibration temperature and frozen thresholds."""
    mv = ModelVersion(
        architecture=architecture,
        data_used=data_used,
        thresholds=json.dumps(thresholds),
        temperature=temperature,
    )
    session.add(mv)
    session.flush()
    return mv


def process_xray_study(
    session: Session,
    image: Image.Image,
    predict_findings: Callable[[Image.Image], Sequence[XrayFindingInput]],
    model_version: ModelVersion,
    language: str = "English",
    data_origin: str = "synthetic",
    max_attempts: int = 3,
    llm_call: Optional[Callable[[str], tuple[str, str, str]]] = None,
) -> XrayPipelineResult:
    """Run quality gate -> model predictor -> DB log (no image stored) -> LLM -> verifier."""
    quality = check_xray_quality(image)
    study = XrayStudy(
        quality_status=quality.status,
        data_origin=data_origin,
    )
    session.add(study)
    session.flush()

    if not quality.accepted:
        session.commit()
        return XrayPipelineResult(
            quality=quality,
            study_id=study.study_id,
            findings=[],
            explanation_text=quality.message,
            verification=None,
            final_status="rejected_quality",
            attempts=0,
        )

    findings = list(predict_findings(image))
    for item in findings:
        session.add(
            ImageFinding(
                study_id=study.study_id,
                model_id=model_version.model_id,
                finding_name=item.finding_name,
                probability=item.probability,
                decision=item.decision,
            )
        )
    session.commit()

    text, ver, final_status, attempts, provider, model_name = run_xray_explanation_pipeline(
        session=session,
        findings=findings,
        language=language,
        max_attempts=max_attempts,
        llm_call=llm_call,
    )
    return XrayPipelineResult(
        quality=quality,
        study_id=study.study_id,
        findings=findings,
        explanation_text=text,
        verification=ver,
        final_status=final_status,
        attempts=attempts,
        provider=provider,
        model_name=model_name,
    )
