"""Deterministic Rule Engine (Section 6).

Database rule rows are the ONLY source of medical facts.
"""

import os
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from core.models import Finding, ReportValue, Rule
from core.units import convert_to_canonical


def _compute_lab_range_flag(
    value: float,
    lab_low: Optional[float],
    lab_high: Optional[float],
) -> tuple[bool, Optional[str]]:
    """Evaluate a value against the lab-printed reference range when provided."""
    if lab_low is None and lab_high is None:
        return False, None
    if lab_low is not None and value < float(lab_low):
        return True, "low"
    if lab_high is not None and value > float(lab_high):
        return True, "high"
    return True, "normal"


def evaluate_report_value(
    session: Session,
    report_value: ReportValue,
    *,
    sex: str = "any",
    age: int = 35,
    app_mode: Optional[str] = None,
) -> Finding:
    """Evaluate a single ReportValue against database rules and persist a Finding row."""
    mode = (app_mode or os.getenv("APP_MODE", "prototype")).strip().lower()
    allowed_statuses = ("reviewed", "draft") if mode == "prototype" else ("reviewed",)

    normalized_val, _ = convert_to_canonical(
        session=session,
        test_id=report_value.test_id,
        value=float(report_value.value),
        from_unit=report_value.unit,
    )

    sex_clean = (sex or "any").strip()
    candidate_rules = session.scalars(
        select(Rule)
        .where(
            Rule.test_id == report_value.test_id,
            Rule.status.in_(allowed_statuses),
            Rule.age_min <= age,
            Rule.age_max >= age,
        )
        .order_by(Rule.version.desc(), Rule.rule_id.asc())
    ).all()

    # Prefer sex-specific rule over 'any' if both exist
    matching_rule: Optional[Rule] = None
    for candidate_sex in ([sex_clean, "any"] if sex_clean != "any" else ["any"]):
        for rule in candidate_rules:
            if rule.sex != candidate_sex:
                continue
            low_ok = rule.low_bound is None or normalized_val >= float(rule.low_bound)
            high_ok = rule.high_bound is None or normalized_val < float(rule.high_bound)
            if low_ok and high_ok:
                matching_rule = rule
                break
        if matching_rule is not None:
            break

    used_lab_range, lab_range_flag = _compute_lab_range_flag(
        float(report_value.value),
        float(report_value.lab_range_low) if report_value.lab_range_low is not None else None,
        float(report_value.lab_range_high) if report_value.lab_range_high is not None else None,
    )

    if matching_rule is None:
        finding = Finding(
            report_id=report_value.report_id,
            test_id=report_value.test_id,
            value_normalized=normalized_val,
            flag="unknown",
            category_label="unknown - ask your doctor",
            rule_id_used=None,
            used_lab_range=used_lab_range,
            lab_range_flag=lab_range_flag,
            is_urgent=False,
        )
    else:
        finding = Finding(
            report_id=report_value.report_id,
            test_id=report_value.test_id,
            value_normalized=normalized_val,
            flag=matching_rule.flag,
            category_label=matching_rule.category_label,
            rule_id_used=matching_rule.rule_id,
            used_lab_range=used_lab_range,
            lab_range_flag=lab_range_flag,
            is_urgent=bool(matching_rule.is_urgent),
        )

    session.add(finding)
    session.flush()
    return finding
