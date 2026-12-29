"""Database engine, session management, and idempotent seeding."""

import os
from typing import Optional

from dotenv import load_dotenv
from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from core.models import (
    Base,
    LLMConfig,
    Rule,
    RuleSource,
    TestCatalog,
    UnitConversion,
    VerifierLexicon,
)

load_dotenv()


def get_database_url(database_url: Optional[str] = None) -> str:
    """Return configured DATABASE_URL, defaulting to local SQLite for offline tests."""
    url = database_url or os.getenv("DATABASE_URL")
    if not url:
        return "sqlite:///./lab_explainer_local.db"
    if url.startswith("postgresql://"):
        # Prefer psycopg2 if psycopg (v3) is not installed.
        try:
            import psycopg  # noqa: F401
            return url.replace("postgresql://", "postgresql+psycopg://", 1)
        except ImportError:
            return url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return url


def create_db_engine(database_url: Optional[str] = None) -> Engine:
    """Create a SQLAlchemy engine for PostgreSQL or SQLite."""
    url = get_database_url(database_url)
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, future=True, connect_args=connect_args)


def get_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Return a configured sessionmaker bound to the given engine."""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create all tables defined in core.models if they do not exist."""
    Base.metadata.create_all(bind=engine)


def seed_prototype_data(session: Session) -> None:
    """Idempotently seed placeholder catalog, conversions, draft rules, LLM config, and verifier lexicon."""
    if session.scalar(select(TestCatalog).limit(1)) is not None:
        return

    fpg = TestCatalog(
        name="Fasting plasma glucose",
        loinc_code="1558-6",
        canonical_unit="mg/dL",
        panel="glucose",
        plain_meaning_en="Blood sugar level after fasting for at least eight hours.",
    )
    ogtt = TestCatalog(
        name="2-hour post-load glucose (OGTT)",
        loinc_code="1521-4",
        canonical_unit="mg/dL",
        panel="glucose",
        plain_meaning_en="Blood sugar level two hours after a glucose drink.",
    )
    hba1c = TestCatalog(
        name="HbA1c",
        loinc_code="4548-4",
        canonical_unit="%",
        panel="glucose",
        plain_meaning_en="Average blood sugar over roughly the past two to three months.",
    )
    session.add_all([fpg, ogtt, hba1c])
    session.flush()

    session.add_all(
        [
            UnitConversion(test_id=fpg.test_id, from_unit="mmol/L", to_unit="mg/dL", factor=18.0182),
            UnitConversion(test_id=fpg.test_id, from_unit="mg/dL", to_unit="mmol/L", factor=0.055499),
            UnitConversion(test_id=ogtt.test_id, from_unit="mmol/L", to_unit="mg/dL", factor=18.0182),
            UnitConversion(test_id=ogtt.test_id, from_unit="mg/dL", to_unit="mmol/L", factor=0.055499),
        ]
    )

    source = RuleSource(
        guideline_name="ADA Standards of Care in Diabetes (Placeholder - Verify)",
        year=2025,
        publisher="American Diabetes Association",
        page_or_url="https://diabetesjournals.org/care",
    )
    session.add(source)
    session.flush()

    # Placeholder draft rules (Section 5.3): low_bound inclusive, high_bound exclusive.
    session.add_all(
        [
            # Fasting plasma glucose (mg/dL)
            Rule(
                test_id=fpg.test_id,
                rule_type="category",
                low_bound=0,
                high_bound=100,
                flag="normal",
                category_label="normal range",
                source_id=source.source_id,
                status="draft",
            ),
            Rule(
                test_id=fpg.test_id,
                rule_type="category",
                low_bound=100,
                high_bound=126,
                flag="high",
                category_label="prediabetes range",
                source_id=source.source_id,
                status="draft",
            ),
            Rule(
                test_id=fpg.test_id,
                rule_type="category",
                low_bound=126,
                high_bound=9999,
                flag="high",
                category_label="diabetes range",
                source_id=source.source_id,
                status="draft",
            ),
            # 2-hour post-load glucose (OGTT) (mg/dL)
            Rule(
                test_id=ogtt.test_id,
                rule_type="category",
                low_bound=0,
                high_bound=140,
                flag="normal",
                category_label="normal range",
                source_id=source.source_id,
                status="draft",
            ),
            Rule(
                test_id=ogtt.test_id,
                rule_type="category",
                low_bound=140,
                high_bound=200,
                flag="high",
                category_label="prediabetes range",
                source_id=source.source_id,
                status="draft",
            ),
            Rule(
                test_id=ogtt.test_id,
                rule_type="category",
                low_bound=200,
                high_bound=9999,
                flag="high",
                category_label="diabetes range",
                source_id=source.source_id,
                status="draft",
            ),
            # HbA1c (%)
            Rule(
                test_id=hba1c.test_id,
                rule_type="category",
                low_bound=0,
                high_bound=5.7,
                flag="normal",
                category_label="normal range",
                source_id=source.source_id,
                status="draft",
            ),
            Rule(
                test_id=hba1c.test_id,
                rule_type="category",
                low_bound=5.7,
                high_bound=6.5,
                flag="high",
                category_label="prediabetes range",
                source_id=source.source_id,
                status="draft",
            ),
            Rule(
                test_id=hba1c.test_id,
                rule_type="category",
                low_bound=6.5,
                high_bound=100,
                flag="high",
                category_label="diabetes range",
                source_id=source.source_id,
                status="draft",
            ),
        ]
    )

    session.add_all(
        [
            LLMConfig(
                provider="gemini",
                model_name="gemini-3.5-flash-lite",
                priority=1,
                enabled=True,
                notes="Primary free tier via Google AI Studio",
            ),
            LLMConfig(
                provider="groq",
                model_name="openai/gpt-oss-20b",
                priority=2,
                enabled=True,
                notes="Fast open-model fallback on Groq free tier",
            ),
            LLMConfig(
                provider="openrouter",
                model_name="openrouter/free",
                priority=3,
                enabled=True,
                notes="Extra free-tier redundancy",
            ),
            LLMConfig(
                provider="ollama",
                model_name="qwen2.5:7b-instruct",
                priority=4,
                enabled=False,
                notes="Private local option for consented data",
            ),
        ]
    )

    # Seed default verifier lexicon for English, Hindi, and Marathi
    lexicon_entries = [
        # English flag words
        ("English", "flag_normal", "normal"),
        ("English", "flag_low", "low"),
        ("English", "flag_high", "high"),
        ("English", "flag_high", "elevated"),
        ("English", "flag_high", "above"),
        ("English", "flag_very_high", "very high"),
        # Hindi flag words
        ("Hindi", "flag_normal", "सामान्य"),
        ("Hindi", "flag_low", "कम"),
        ("Hindi", "flag_high", "अधिक"),
        ("Hindi", "flag_high", "ज़्यादा"),
        ("Hindi", "flag_high", "बढ़ा"),
        ("Hindi", "flag_high", "उच्च"),
        # Marathi flag words
        ("Marathi", "flag_normal", "सामान्य"),
        ("Marathi", "flag_low", "कमी"),
        ("Marathi", "flag_high", "जास्त"),
        ("Marathi", "flag_high", "वाढलेले"),
        ("Marathi", "flag_high", "उच्च"),
        # Banned claims (diagnosis, dosing, doctor-is-wrong)
        ("English", "banned_claim", "you have diabetes"),
        ("English", "banned_claim", "diagnosed with"),
        ("English", "banned_claim", "take metformin"),
        ("English", "banned_claim", "start insulin"),
        ("English", "banned_claim", "mg daily"),
        ("English", "banned_claim", "doctor is wrong"),
        ("English", "banned_claim", "your doctor made a mistake"),
        ("Hindi", "banned_claim", "आपको मधुमेह है"),
        ("Hindi", "banned_claim", "आपको डायबिटीज है"),
        ("Hindi", "banned_claim", "दवा लें"),
        ("Hindi", "banned_claim", "डॉक्टर गलत हैं"),
        ("Marathi", "banned_claim", "तुम्हाला मधुमेह आहे"),
        ("Marathi", "banned_claim", "औषध घ्या"),
        ("Marathi", "banned_claim", "डॉक्टर चुकीचे आहेत"),
        # Version 3: Uncertainty phrases (for Module 2 'flag' / 'uncertain')
        ("English", "uncertainty", "may"),
        ("English", "uncertainty", "might"),
        ("English", "uncertainty", "can't tell"),
        ("English", "uncertainty", "cannot tell"),
        ("English", "uncertainty", "uncertain"),
        ("English", "uncertainty", "possible"),
        ("Hindi", "uncertainty", "हो सकता"),
        ("Hindi", "uncertainty", "संकेत"),
        ("Hindi", "uncertainty", "नहीं बता सकता"),
        ("Hindi", "uncertainty", "अनिश्चित"),
        ("Marathi", "uncertainty", "असू शकते"),
        ("Marathi", "uncertainty", "संकेत"),
        ("Marathi", "uncertainty", "सांगू शकत नाही"),
        ("Marathi", "uncertainty", "अनिश्चित"),
        # Version 3: Negation / caution phrases (for Module 2 'not_flagged')
        ("English", "negation", "did not flag"),
        ("English", "negation", "not flagged"),
        ("English", "negation", "does not rule it out"),
        ("English", "negation", "does not rule out"),
        ("Hindi", "negation", "फ्लैग नहीं किया"),
        ("Hindi", "negation", "खारिज नहीं करता"),
        ("Marathi", "negation", "फ्लॅग केले नाही"),
        ("Marathi", "negation", "नाकारता येत नाही"),
        # Version 3: X-ray safety banned claims
        ("English", "banned_claim", "your x-ray is normal"),
        ("English", "banned_claim", "x-ray is normal"),
        ("English", "banned_claim", "ruled out"),
        ("English", "banned_claim", "no disease"),
        ("English", "banned_claim", "definitely"),
        ("Hindi", "banned_claim", "एक्स-रे सामान्य है"),
        ("Hindi", "banned_claim", "बीमारी नहीं है"),
        ("Marathi", "banned_claim", "एक्स-रे सामान्य आहे"),
        ("Marathi", "banned_claim", "आजार नाही"),
    ]
    session.add_all(
        [VerifierLexicon(language=lang, entry_type=etype, phrase=phrase) for lang, etype, phrase in lexicon_entries]
    )
    session.commit()
    seed_lft_data(session)


def seed_lft_data(session: Session) -> None:
    """Idempotently seed placeholder conservative LFT rules (Scope #2, status='draft')."""
    if session.scalar(select(TestCatalog).where(TestCatalog.name == "SGPT (ALT)")) is not None:
        return

    sgpt = TestCatalog(
        name="SGPT (ALT)",
        loinc_code="1742-6",
        canonical_unit="U/L",
        panel="liver",
        plain_meaning_en="A liver enzyme that can rise when liver cells are stressed or irritated.",
    )
    sgot = TestCatalog(
        name="SGOT (AST)",
        loinc_code="1920-8",
        canonical_unit="U/L",
        panel="liver",
        plain_meaning_en="An enzyme found in the liver and muscles.",
    )
    alp = TestCatalog(
        name="ALP",
        loinc_code="6768-6",
        canonical_unit="U/L",
        panel="liver",
        plain_meaning_en="An enzyme related to the liver, bile ducts, and bones.",
    )
    ggt = TestCatalog(
        name="GGT",
        loinc_code="2324-2",
        canonical_unit="U/L",
        panel="liver",
        plain_meaning_en="An enzyme related to the liver and bile ducts.",
    )
    bili = TestCatalog(
        name="Total Bilirubin",
        loinc_code="1975-2",
        canonical_unit="mg/dL",
        panel="liver",
        plain_meaning_en="A yellow pigment processed by the liver.",
    )
    session.add_all([sgpt, sgot, alp, ggt, bili])
    session.flush()

    lft_source = RuleSource(
        guideline_name="Standard Adult LFT Reference Ranges (Placeholder - Verify with Lab & Clinician)",
        year=2025,
        publisher="Placeholder",
        page_or_url="",
    )
    session.add(lft_source)
    session.flush()

    session.add_all(
        [
            Rule(test_id=sgpt.test_id, rule_type="range", age_min=18, age_max=120, low_bound=0, high_bound=56, flag="normal", category_label="typical adult reference range", source_id=lft_source.source_id, status="draft"),
            Rule(test_id=sgpt.test_id, rule_type="range", age_min=18, age_max=120, low_bound=56, high_bound=9999, flag="high", category_label="above typical adult reference range (discuss with doctor)", source_id=lft_source.source_id, status="draft"),
            Rule(test_id=sgot.test_id, rule_type="range", age_min=18, age_max=120, low_bound=0, high_bound=40, flag="normal", category_label="typical adult reference range", source_id=lft_source.source_id, status="draft"),
            Rule(test_id=sgot.test_id, rule_type="range", age_min=18, age_max=120, low_bound=40, high_bound=9999, flag="high", category_label="above typical adult reference range (discuss with doctor)", source_id=lft_source.source_id, status="draft"),
            Rule(test_id=alp.test_id, rule_type="range", age_min=18, age_max=120, low_bound=0, high_bound=44, flag="low", category_label="below typical adult reference range (discuss with doctor)", source_id=lft_source.source_id, status="draft"),
            Rule(test_id=alp.test_id, rule_type="range", age_min=18, age_max=120, low_bound=44, high_bound=147, flag="normal", category_label="typical adult reference range", source_id=lft_source.source_id, status="draft"),
            Rule(test_id=alp.test_id, rule_type="range", age_min=18, age_max=120, low_bound=147, high_bound=9999, flag="high", category_label="above typical adult reference range (discuss with doctor)", source_id=lft_source.source_id, status="draft"),
            Rule(test_id=ggt.test_id, rule_type="range", age_min=18, age_max=120, low_bound=0, high_bound=60, flag="normal", category_label="typical adult reference range", source_id=lft_source.source_id, status="draft"),
            Rule(test_id=ggt.test_id, rule_type="range", age_min=18, age_max=120, low_bound=60, high_bound=9999, flag="high", category_label="above typical adult reference range (discuss with doctor)", source_id=lft_source.source_id, status="draft"),
            Rule(test_id=bili.test_id, rule_type="range", age_min=18, age_max=120, low_bound=0, high_bound=1.2, flag="normal", category_label="typical adult reference range", source_id=lft_source.source_id, status="draft"),
            Rule(test_id=bili.test_id, rule_type="range", age_min=18, age_max=120, low_bound=1.2, high_bound=9999, flag="high", category_label="above typical adult reference range (discuss with doctor)", source_id=lft_source.source_id, status="draft"),
        ]
    )
    session.commit()
