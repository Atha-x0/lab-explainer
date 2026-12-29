"""SQLAlchemy ORM models matching sql/schema.sql (Section 5)."""

from datetime import date, datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    Numeric,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base declarative class for all database tables."""


class TestCatalog(Base):
    __test__ = False
    __tablename__ = "test_catalog"

    test_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    loinc_code: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    canonical_unit: Mapped[str] = mapped_column(Text, nullable=False)
    panel: Mapped[str] = mapped_column(Text, nullable=False)
    plain_meaning_en: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class UnitConversion(Base):
    __tablename__ = "unit_conversion"
    __table_args__ = (UniqueConstraint("test_id", "from_unit", "to_unit"),)

    conversion_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    test_id: Mapped[int] = mapped_column(ForeignKey("test_catalog.test_id"), nullable=False)
    from_unit: Mapped[str] = mapped_column(Text, nullable=False)
    to_unit: Mapped[str] = mapped_column(Text, nullable=False)
    factor: Mapped[float] = mapped_column(Numeric(18, 8), nullable=False)


class RuleSource(Base):
    __tablename__ = "rule_source"

    source_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    guideline_name: Mapped[str] = mapped_column(Text, nullable=False)
    year: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    publisher: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    page_or_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class Rule(Base):
    __tablename__ = "rule"
    __table_args__ = (CheckConstraint("rule_type IN ('range', 'category')"),)

    rule_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    test_id: Mapped[int] = mapped_column(ForeignKey("test_catalog.test_id"), nullable=False)
    rule_type: Mapped[str] = mapped_column(Text, nullable=False)
    sex: Mapped[str] = mapped_column(Text, default="any")
    age_min: Mapped[int] = mapped_column(Integer, default=0)
    age_max: Mapped[int] = mapped_column(Integer, default=120)
    low_bound: Mapped[Optional[float]] = mapped_column(Numeric(12, 4), nullable=True)
    high_bound: Mapped[Optional[float]] = mapped_column(Numeric(12, 4), nullable=True)
    flag: Mapped[str] = mapped_column(Text, nullable=False)
    category_label: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_urgent: Mapped[bool] = mapped_column(Boolean, default=False)
    urgent_message_key: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_id: Mapped[Optional[int]] = mapped_column(ForeignKey("rule_source.source_id"), nullable=True)
    status: Mapped[str] = mapped_column(Text, default="draft")
    reviewer: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reviewed_on: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    version: Mapped[int] = mapped_column(Integer, default=1)

    test: Mapped["TestCatalog"] = relationship()


class Report(Base):
    __tablename__ = "report"
    __table_args__ = (CheckConstraint("data_origin IN ('synthetic', 'consented', 'public')"),)

    report_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    anon_user_id: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    report_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    age_band: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    sex: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    data_origin: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class ReportValue(Base):
    __tablename__ = "report_value"

    value_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    report_id: Mapped[int] = mapped_column(ForeignKey("report.report_id"), nullable=False)
    test_id: Mapped[int] = mapped_column(ForeignKey("test_catalog.test_id"), nullable=False)
    value: Mapped[float] = mapped_column(Numeric(12, 4), nullable=False)
    unit: Mapped[str] = mapped_column(Text, nullable=False)
    lab_range_low: Mapped[Optional[float]] = mapped_column(Numeric(12, 4), nullable=True)
    lab_range_high: Mapped[Optional[float]] = mapped_column(Numeric(12, 4), nullable=True)


class Finding(Base):
    __tablename__ = "finding"

    finding_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    report_id: Mapped[int] = mapped_column(ForeignKey("report.report_id"), nullable=False)
    test_id: Mapped[int] = mapped_column(ForeignKey("test_catalog.test_id"), nullable=False)
    value_normalized: Mapped[Optional[float]] = mapped_column(Numeric(12, 4), nullable=True)
    flag: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    category_label: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    rule_id_used: Mapped[Optional[int]] = mapped_column(ForeignKey("rule.rule_id"), nullable=True)
    used_lab_range: Mapped[bool] = mapped_column(Boolean, default=False)
    lab_range_flag: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_urgent: Mapped[bool] = mapped_column(Boolean, default=False)

    test: Mapped["TestCatalog"] = relationship()


class Explanation(Base):
    __tablename__ = "explanation"

    explanation_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    report_id: Mapped[int] = mapped_column(ForeignKey("report.report_id"), nullable=False)
    language: Mapped[str] = mapped_column(Text, nullable=False)
    provider: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    model_name: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    prompt_version: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    text_body: Mapped[str] = mapped_column(Text, nullable=False)
    questions_for_doctor: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class Verification(Base):
    __tablename__ = "verification"
    __table_args__ = (CheckConstraint("final_status IN ('pass', 'fallback_template')"),)

    verification_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    explanation_id: Mapped[int] = mapped_column(ForeignKey("explanation.explanation_id"), nullable=False)
    numbers_ok: Mapped[bool] = mapped_column(Boolean, nullable=False)
    flags_ok: Mapped[bool] = mapped_column(Boolean, nullable=False)
    banned_claim_found: Mapped[bool] = mapped_column(Boolean, nullable=False)
    headers_ok: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    final_status: Mapped[str] = mapped_column(Text, nullable=False)


class LLMConfig(Base):
    __tablename__ = "llm_config"

    config_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    provider: Mapped[str] = mapped_column(Text, nullable=False)
    model_name: Mapped[str] = mapped_column(Text, nullable=False)
    priority: Mapped[int] = mapped_column(Integer, nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class VerifierLexicon(Base):
    __tablename__ = "verifier_lexicon"
    __table_args__ = (
        CheckConstraint(
            "entry_type IN ('flag_low', 'flag_normal', 'flag_high', 'flag_very_high', 'uncertainty', 'negation', 'banned_claim')"
        ),
    )

    lexicon_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    language: Mapped[str] = mapped_column(Text, nullable=False)
    entry_type: Mapped[str] = mapped_column(Text, nullable=False)
    phrase: Mapped[str] = mapped_column(Text, nullable=False)


class XrayStudy(Base):
    """Version 3: Anonymous chest X-ray study metadata (never stores raw image or identity)."""

    __tablename__ = "xray_study"
    __table_args__ = (
        CheckConstraint(
            "quality_status IN ('accepted', 'rejected_blur', 'rejected_exposure', 'rejected_not_cxr')"
        ),
        CheckConstraint("data_origin IN ('synthetic', 'consented', 'public')"),
    )

    study_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    report_id: Mapped[Optional[int]] = mapped_column(ForeignKey("report.report_id"), nullable=True)
    quality_status: Mapped[str] = mapped_column(Text, nullable=False)
    data_origin: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class ModelVersion(Base):
    """Version 3: Registered ML model version, calibration temperature, and frozen thresholds."""

    __tablename__ = "model_version"

    model_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    architecture: Mapped[str] = mapped_column(Text, nullable=False)
    data_used: Mapped[str] = mapped_column(Text, nullable=False)
    thresholds: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    temperature: Mapped[float] = mapped_column(Numeric(8, 4), default=1.0)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())


class ImageFinding(Base):
    """Version 3: Per-finding ML prediction and abstention decision for a chest X-ray study."""

    __tablename__ = "image_finding"
    __table_args__ = (
        CheckConstraint(
            "finding_name IN ('cardiomegaly', 'pleural effusion', 'consolidation')"
        ),
        CheckConstraint("decision IN ('flag', 'not_flagged', 'uncertain')"),
    )

    image_finding_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    study_id: Mapped[int] = mapped_column(ForeignKey("xray_study.study_id"), nullable=False)
    model_id: Mapped[int] = mapped_column(ForeignKey("model_version.model_id"), nullable=False)
    finding_name: Mapped[str] = mapped_column(Text, nullable=False)
    probability: Mapped[Optional[float]] = mapped_column(Numeric(8, 6), nullable=True)
    decision: Mapped[str] = mapped_column(Text, nullable=False)

    study: Mapped["XrayStudy"] = relationship()
    model_version: Mapped["ModelVersion"] = relationship()


class EvalItem(Base):
    __tablename__ = "eval_item"

    item_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    test_id: Mapped[int] = mapped_column(ForeignKey("test_catalog.test_id"), nullable=False)
    input_value: Mapped[float] = mapped_column(Numeric(12, 4), nullable=False)
    unit: Mapped[str] = mapped_column(Text, nullable=False)
    sex: Mapped[str] = mapped_column(Text, default="any")
    age: Mapped[int] = mapped_column(Integer, default=35)
    expected_flag: Mapped[str] = mapped_column(Text, nullable=False)
    reviewed_by: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class EvalResult(Base):
    __tablename__ = "eval_result"
    __table_args__ = (CheckConstraint("system_variant IN ('raw_llm', 'rule_grounded', 'template')"),)

    result_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(Text, nullable=False)
    item_id: Mapped[int] = mapped_column(ForeignKey("eval_item.item_id"), nullable=False)
    system_variant: Mapped[str] = mapped_column(Text, nullable=False)
    metric: Mapped[str] = mapped_column(Text, nullable=False)
    score: Mapped[float] = mapped_column(Numeric(12, 4), nullable=False)


class Rating(Base):
    __tablename__ = "rating"
    __table_args__ = (
        CheckConstraint("rater_type IN ('native', 'clinician', 'user')"),
        CheckConstraint("clarity BETWEEN 1 AND 5"),
        CheckConstraint("correctness BETWEEN 1 AND 5"),
        CheckConstraint("tone BETWEEN 1 AND 5"),
    )

    rating_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    explanation_id: Mapped[int] = mapped_column(ForeignKey("explanation.explanation_id"), nullable=False)
    rater_type: Mapped[str] = mapped_column(Text, nullable=False)
    clarity: Mapped[int] = mapped_column(Integer, nullable=False)
    correctness: Mapped[int] = mapped_column(Integer, nullable=False)
    tone: Mapped[int] = mapped_column(Integer, nullable=False)
    comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
