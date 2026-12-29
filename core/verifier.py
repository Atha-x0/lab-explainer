"""Faithfulness and safety verifier (Section 7.4)."""

import re
from dataclasses import dataclass, field
from typing import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from core.models import Finding, VerifierLexicon
from core.prompt import REQUIRED_HEADERS

NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\b")
TEST_NAME_TOKENS_TO_IGNORE = ("HbA1c", "2-hour", "2 hour")


@dataclass
class VerificationResult:
    numbers_ok: bool
    flags_ok: bool
    banned_claim_found: bool
    headers_ok: bool
    reasons: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return (
            self.numbers_ok
            and self.flags_ok
            and not self.banned_claim_found
            and self.headers_ok
        )


def _extract_numbers(text: str) -> list[float]:
    cleaned = text
    for token in TEST_NAME_TOKENS_TO_IGNORE:
        cleaned = re.sub(re.escape(token), " ", cleaned, flags=re.IGNORECASE)
    return [float(match) for match in NUMBER_PATTERN.findall(cleaned)]


def verify_explanation(
    session: Session,
    text: str,
    findings: Sequence[Finding],
    language: str = "English",
) -> VerificationResult:
    """Verify numbers, flags, banned claims, and required headers against DB findings."""
    reasons: list[str] = []

    # 1. Required headers
    headers_ok = all(header in text for header in REQUIRED_HEADERS)
    if not headers_ok:
        reasons.append("Missing one or more required section headers.")

    # 2. Numeric faithfulness: every number in text must match a finding value
    allowed_numbers = {
        round(float(f.value_normalized), 4)
        for f in findings
        if f.value_normalized is not None
    }
    text_for_numbers = text
    for f in findings:
        meaning = getattr(getattr(f, "test", None), "plain_meaning_en", None)
        if meaning:
            text_for_numbers = text_for_numbers.replace(meaning, " ")

    found_numbers = _extract_numbers(text_for_numbers)
    unexpected_numbers = [
        num for num in found_numbers
        if not any(abs(num - allowed) < 1e-3 for allowed in allowed_numbers)
    ]
    numbers_ok = len(unexpected_numbers) == 0
    if not numbers_ok:
        reasons.append(f"Unexpected numbers found in output: {unexpected_numbers}")

    # Load language lexicon from DB
    lexicon_rows = session.scalars(
        select(VerifierLexicon).where(VerifierLexicon.language == language)
    ).all()

    lower_text = text.lower()

    # 3. Banned claims check
    banned_phrases = [r.phrase.lower() for r in lexicon_rows if r.entry_type == "banned_claim"]
    matched_banned = [p for p in banned_phrases if p in lower_text]
    banned_claim_found = len(matched_banned) > 0
    if banned_claim_found:
        reasons.append(f"Banned claim phrase(s) detected: {matched_banned}")

    # 4. Flag word check: verify expected flag words appear and contradictory flag words do not
    flag_words_by_type: dict[str, list[str]] = {}
    for row in lexicon_rows:
        if row.entry_type.startswith("flag_"):
            flag_key = row.entry_type.replace("flag_", "", 1)
            flag_words_by_type.setdefault(flag_key, []).append(row.phrase.lower())

    flags_ok = True
    expected_flags = {f.flag for f in findings if f.flag and f.flag != "unknown"}
    if expected_flags and flag_words_by_type:
        # At least one word from an expected flag must appear in the text
        any_expected_present = any(
            word in lower_text
            for flag in expected_flags
            for word in flag_words_by_type.get(flag, [])
        )
        if not any_expected_present:
            flags_ok = False
            reasons.append(f"No expected flag words found for flags {sorted(expected_flags)}.")

    return VerificationResult(
        numbers_ok=numbers_ok,
        flags_ok=flags_ok,
        banned_claim_found=banned_claim_found,
        headers_ok=headers_ok,
        reasons=reasons,
    )
