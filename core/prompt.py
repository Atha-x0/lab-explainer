"""Prompt builder and plain-text section parser (Section 7.3)."""

from typing import Optional, Sequence

from core.models import Finding, TestCatalog

PROMPT_VERSION = "v1.1"
REQUIRED_HEADERS = (
    "SUMMARY:",
    "EACH_TEST:",
    "QUESTIONS_FOR_DOCTOR:",
    "WHEN_TO_SEEK_URGENT_HELP:",
)


def _format_number(val: float) -> str:
    """Format numeric value cleanly without trailing .0 when integer."""
    num = float(val)
    if num.is_integer():
        return str(int(num))
    return f"{num:g}"


def format_findings_lines(findings: Sequence[Finding]) -> list[str]:
    """Convert Finding ORM rows into plain-text lines for the LLM prompt."""
    lines: list[str] = []
    for f in findings:
        test: TestCatalog = f.test
        val_str = _format_number(float(f.value_normalized)) if f.value_normalized is not None else "unknown"
        line = f"{test.name} = {val_str} {test.canonical_unit} | flag: {f.flag} | category: {f.category_label}"
        if f.used_lab_range and f.lab_range_flag and f.lab_range_flag != f.flag:
            line += f" | lab_range_flag: {f.lab_range_flag}"
        if f.is_urgent:
            line += " | urgent: true"
        lines.append(line)
    return lines


def build_prompt(
    findings: Sequence[Finding],
    language: str,
    flag_words: Optional[dict[str, str]] = None,
) -> str:
    """Build the grounded plain-text prompt matching Section 7.3."""
    findings_block = "\n".join(format_findings_lines(findings))
    flag_hint = ""
    if flag_words:
        pairs = ", ".join(f"{k} -> {v}" for k, v in flag_words.items())
        flag_hint = f"- Use these exact {language} flag words: {pairs}.\n"
    return (
        "ROLE: You explain lab results to a non-medical person in simple words.\n"
        "RULES:\n"
        "- Use ONLY the FINDINGS below. Do not add facts.\n"
        "- Do not diagnose. Do not mention medicines or doses.\n"
        "- Never say a doctor is wrong. Suggest asking the doctor.\n"
        "- Repeat each number exactly as given.\n"
        f"- Language: {language}. Short sentences. Simple words.\n"
        f"{flag_hint}"
        "FINDINGS:\n"
        f"{findings_block}\n"
        "OUTPUT HEADERS (use exactly):\n"
        "SUMMARY:\n"
        "EACH_TEST:\n"
        "QUESTIONS_FOR_DOCTOR:\n"
        "WHEN_TO_SEEK_URGENT_HELP:"
    )


def parse_sections(text: str) -> dict[str, str]:
    """Split an LLM response by the four required headers."""
    sections: dict[str, str] = {}
    positions: list[tuple[int, str]] = []
    for header in REQUIRED_HEADERS:
        idx = text.find(header)
        if idx != -1:
            positions.append((idx, header))

    positions.sort(key=lambda item: item[0])
    for i, (start_idx, header) in enumerate(positions):
        content_start = start_idx + len(header)
        content_end = positions[i + 1][0] if i + 1 < len(positions) else len(text)
        key = header.rstrip(":")
        sections[key] = text[content_start:content_end].strip()
    return sections
