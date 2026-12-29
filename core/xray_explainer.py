"""Grounded prompt, verifier, and safe multilingual templates for Module 2 (Chest X-ray).

Enforces V3 Section 3 & Section 8 rules strictly:
- Uses ONLY the 3 checked findings (cardiomegaly, pleural effusion, consolidation).
- Preserves 'may' / 'did not flag, does not rule it out' / 'can't tell' wording.
- Rejects extra findings, banned diagnosis/normal/medication claims, missing headers.
- Appends the fixed urgent-care safety line on every output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session

from core.models import VerifierLexicon
from ml.constants import (
    DECISION_FLAG,
    DECISION_NOT_FLAGGED,
    DECISION_UNCERTAIN,
    FINDING_NAMES,
)

XRAY_REQUIRED_HEADERS: tuple[str, ...] = (
    "SUMMARY",
    "EACH_FINDING",
    "QUESTIONS_FOR_DOCTOR",
    "WHEN_TO_SEEK_URGENT_HELP",
)

FIXED_SAFETY_LINE = (
    "This is not a diagnosis. If you have breathing difficulty, chest pain or feel very unwell, "
    "get medical care now, whatever this app shows."
)

# Extra conditions/findings that must NOT be invented by the LLM for Module 2
EXTRA_FINDING_TERMS = (
    "pneumothorax",
    "tuberculosis",
    "pneumonia",
    "fracture",
    "lung cancer",
    "tumor",
    "nodule",
    "pulmonary edema",
    "atelectasis",
    "covid",
    "asthma",
    "bronchitis",
    "fibrosis",
    "निमोनिया",
    "टीबी",
    "कैंसर",
    "न्यूमोनिया",
    "कर्करोग",
)

# Localized display labels for verifier matching & templates
FINDING_DISPLAY: dict[str, dict[str, str]] = {
    "English": {
        "cardiomegaly": "cardiomegaly",
        "pleural effusion": "pleural effusion",
        "consolidation": "consolidation",
    },
    "Hindi": {
        "cardiomegaly": "कार्डियोमेगाली (cardiomegaly)",
        "pleural effusion": "प्लूरल इफ्यूजन (pleural effusion)",
        "consolidation": "कंसोलिडेशन (consolidation)",
    },
    "Marathi": {
        "cardiomegaly": "कार्डिओमेगाली (cardiomegaly)",
        "pleural effusion": "प्ल्युरल इफ्युजन (pleural effusion)",
        "consolidation": "कन्सोलिडेशन (consolidation)",
    },
}

NUMBER_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\b")


@dataclass(frozen=True)
class XrayFindingInput:
    finding_name: str
    decision: str  # flag | not_flagged | uncertain
    probability: float | None = None


@dataclass
class XrayVerificationResult:
    headers_ok: bool
    findings_ok: bool
    decisions_ok: bool
    numbers_ok: bool
    extra_finding_found: bool
    banned_claim_found: bool
    reasons: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return (
            self.headers_ok
            and self.findings_ok
            and self.decisions_ok
            and self.numbers_ok
            and not self.extra_finding_found
            and not self.banned_claim_found
        )


def _format_finding_state_en(item: XrayFindingInput) -> str:
    if item.decision == DECISION_FLAG:
        return f"The model saw signs that may suggest {item.finding_name}. Please confirm with a doctor."
    if item.decision == DECISION_NOT_FLAGGED:
        return f"The model did not flag {item.finding_name}. This does not rule it out."
    return f"The model can't tell about {item.finding_name}."


def build_xray_prompt(findings: Sequence[XrayFindingInput], language: str = "English") -> str:
    """Build strict grounding prompt per V3 Section 8."""
    lines = [
        f"- finding: {f.finding_name} | decision: {f.decision} | state_text: {_format_finding_state_en(f)}"
        for f in findings
    ]
    findings_block = "\n".join(lines)
    headers_str = ", ".join(XRAY_REQUIRED_HEADERS)
    return (
        "You explain results to a non-medical person. Use ONLY the FINDINGS below. "
        "Do not add facts, diagnose, or mention medicines or doses. "
        "Never say a result is normal or ruled out. "
        "Keep 'may' and 'can't tell' wording. "
        f"Language: {language}. "
        f"Include these exact headers: {headers_str}.\n\n"
        "FINDINGS:\n"
        f"{findings_block}\n\n"
        "Rules:\n"
        "1. Mention each finding name exactly (you may add plain local translation in parentheses).\n"
        "2. Do not mention any other disease or condition.\n"
        "3. Do not invent percentages or numbers.\n"
        "4. In QUESTIONS_FOR_DOCTOR, give 2-3 calm questions the user can ask a doctor.\n"
        "5. In WHEN_TO_SEEK_URGENT_HELP, remind them to seek care urgently for breathing difficulty, "
        "chest pain, or feeling very unwell.\n"
    )


def render_xray_safe_template(findings: Sequence[XrayFindingInput], language: str = "English") -> str:
    """Deterministic fallback explanation guaranteed to pass the V3 Module 2 verifier."""
    labels = FINDING_DISPLAY.get(language, FINDING_DISPLAY["English"])

    if language == "Hindi":
        summary = "यह एक शोध प्रोटोटाइप है और निदान नहीं है। मॉडल ने केवल नीचे दिए गए संकेतों की जाँच की है।"
        lines = []
        for f in findings:
            name = labels.get(f.finding_name, f.finding_name)
            if f.decision == DECISION_FLAG:
                lines.append(f"- {name}: मॉडल को ऐसे संकेत दिखे जो {f.finding_name} की संभावना दर्शा सकते हैं। कृपया डॉक्टर से पुष्टि करें।")
            elif f.decision == DECISION_NOT_FLAGGED:
                lines.append(f"- {name}: मॉडल ने इसे फ्लैग नहीं किया। यह इसे खारिज नहीं करता।")
            else:
                lines.append(f"- {name}: मॉडल इस बारे में नहीं बता सकता (अनिश्चित)।")
        questions = (
            "- क्या इस एक्स-रे की औपचारिक जांच रेडियोलॉजिस्ट या डॉक्टर से करानी चाहिए?\n"
            "- मेरे लक्षणों और इतिहास के अनुसार अगला सुरक्षित कदम क्या है?"
        )
        urgent = "यदि आपको सांस लेने में कठिनाई हो, सीने में दर्द हो या बहुत अस्वस्थ महसूस हो, तो तुरंत चिकित्सा सहायता लें।"
    elif language == "Marathi":
        summary = "हा एक संशोधन प्रोटोटाइप आहे आणि निदान नाही. मॉडेलने फक्त खालील संकेतांची तपासणी केली आहे."
        lines = []
        for f in findings:
            name = labels.get(f.finding_name, f.finding_name)
            if f.decision == DECISION_FLAG:
                lines.append(f"- {name}: मॉडेलला {f.finding_name} चे संकेत दिसले जे असू शकते की महत्त्वाचे असतील. कृपया डॉक्टरांकडून खात्री करा.")
            elif f.decision == DECISION_NOT_FLAGGED:
                lines.append(f"- {name}: मॉडेलने हे फ्लॅग केले नाही. त्यामुळे हे नाकारता येत नाही.")
            else:
                lines.append(f"- {name}: मॉडेल याबद्दल सांगू शकत नाही (अनिश्चित).")
        questions = (
            "- या एक्स-रे ची तपासणी रेडिओलॉजिस्ट किंवा डॉक्टरांकडून करून घ्यावी का?\n"
            "- माझ्या लक्षणांनुसार पुढील योग्य पाऊल कोणते?"
        )
        urgent = "तुम्हाला श्वास घेण्यास त्रास होत असल्यास, छातीत दुखत असल्यास किंवा खूप अस्वस्थ वाटत असल्यास तातडीने वैद्यकीय मदत घ्या."
    else:
        summary = "This is a research prototype, not a diagnosis. Below is what the model reported for each checked finding."
        lines = [f"- {_format_finding_state_en(f)}" for f in findings]
        questions = (
            "- Can a doctor or radiologist review the actual X-ray film?\n"
            "- Given my symptoms and history, what follow-up steps should I take?"
        )
        urgent = FIXED_SAFETY_LINE

    return (
        f"SUMMARY\n{summary}\n\n"
        f"EACH_FINDING\n" + "\n".join(lines) + "\n\n"
        f"QUESTIONS_FOR_DOCTOR\n{questions}\n\n"
        f"WHEN_TO_SEEK_URGENT_HELP\n{urgent}"
    )


def verify_xray_explanation(
    session: Session,
    text: str,
    findings: Sequence[XrayFindingInput],
    language: str = "English",
) -> XrayVerificationResult:
    """Verify Module 2 explanation against exact findings, decisions, and safety rules."""
    reasons: list[str] = []
    lower_text = text.lower()

    # 1. Required headers (V3 Section 8 uses EACH_FINDING)
    headers_ok = all(header in text for header in XRAY_REQUIRED_HEADERS)
    if not headers_ok:
        reasons.append("Missing one or more required section headers.")

    # 2. Every finding present
    missing_findings = [f.finding_name for f in findings if f.finding_name.lower() not in lower_text]
    findings_ok = len(missing_findings) == 0
    if not findings_ok:
        reasons.append(f"Missing expected finding(s): {missing_findings}")

    # 3. Load language lexicon from DB (uncertainty, negation, banned_claim)
    lexicon_rows = session.scalars(
        select(VerifierLexicon).where(VerifierLexicon.language == language)
    ).all()
    uncertainty_phrases = [r.phrase.lower() for r in lexicon_rows if r.entry_type == "uncertainty"]
    negation_phrases = [r.phrase.lower() for r in lexicon_rows if r.entry_type == "negation"]
    banned_phrases = [r.phrase.lower() for r in lexicon_rows if r.entry_type == "banned_claim"]

    # Always include core safety banned claims even if DB lexicon is partial
    fallback_banned = ("your x-ray is normal", "x-ray is normal", "ruled out", "you have ", "definitely ")
    all_banned = list(dict.fromkeys([*banned_phrases, *fallback_banned]))

    # Note: remove legitimate negation / conditional urgent-care phrases before scanning banned claims
    sanitized_for_banned = re.sub(
        r"does not rule (?:it )?out|doesn't rule (?:it )?out|if you have breathing difficulty|if you have chest pain",
        " ",
        lower_text,
    )
    matched_banned = [p for p in all_banned if p in sanitized_for_banned]
    banned_claim_found = len(matched_banned) > 0
    if banned_claim_found:
        reasons.append(f"Banned claim phrase(s) detected: {matched_banned}")

    # 4. Extra/unlisted findings check
    matched_extra = [term for term in EXTRA_FINDING_TERMS if term.lower() in lower_text]
    extra_finding_found = len(matched_extra) > 0
    if extra_finding_found:
        reasons.append(f"Extra unlisted finding(s) detected: {matched_extra}")

    # 5. Decision-preserving phrasing checks
    decisions_ok = True
    decisions_present = {f.decision for f in findings}
    if DECISION_FLAG in decisions_present or DECISION_UNCERTAIN in decisions_present:
        if uncertainty_phrases and not any(p in lower_text for p in uncertainty_phrases):
            decisions_ok = False
            reasons.append("Missing required uncertainty wording ('may' / 'can't tell').")
    if DECISION_NOT_FLAGGED in decisions_present:
        if negation_phrases and not any(p in lower_text for p in negation_phrases):
            decisions_ok = False
            reasons.append("Missing required non-flag / does-not-rule-out wording.")

    # 6. Numbers check: allow none unless matching a finding probability (percentage or 0-1)
    allowed_numbers: set[float] = set()
    for f in findings:
        if f.probability is not None:
            allowed_numbers.add(round(float(f.probability), 2))
            allowed_numbers.add(round(float(f.probability) * 100.0, 1))
    # Ignore numbered bullet/question markers like "1.", "2.", "3."
    found_numbers = [
        float(m)
        for m in NUMBER_PATTERN.findall(text)
        if not re.search(rf"(?:^|\n)\s*{re.escape(m)}[\.\)]\s", text)
    ]
    unexpected_numbers = [
        num for num in found_numbers
        if not any(abs(num - allowed) < 0.05 for allowed in allowed_numbers)
    ]
    numbers_ok = len(unexpected_numbers) == 0
    if not numbers_ok:
        reasons.append(f"Unexpected numbers found in X-ray explanation: {unexpected_numbers}")

    return XrayVerificationResult(
        headers_ok=headers_ok,
        findings_ok=findings_ok,
        decisions_ok=decisions_ok,
        numbers_ok=numbers_ok,
        extra_finding_found=extra_finding_found,
        banned_claim_found=banned_claim_found,
        reasons=reasons,
    )


def ensure_safety_line(text: str) -> str:
    """Append the mandatory V3 fixed safety line if not already present."""
    if FIXED_SAFETY_LINE in text:
        return text
    return f"{text.rstrip()}\n\n---\n**Safety Note:** {FIXED_SAFETY_LINE}"
