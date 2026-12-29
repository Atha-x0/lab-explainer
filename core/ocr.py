"""Local OCR and text extraction for lab report PDFs and photos (Section 4.3 & 9).

Runs 100% locally so no PII (names, phones, lab/doctor IDs) ever leaves the machine.
Always pair with a user confirm-values screen before running the rule engine.
"""

import io
import os
import re
import shutil
from dataclasses import dataclass
from typing import Optional

import pymupdf
import pytesseract
from PIL import Image, ImageOps


class OCRUnavailableError(RuntimeError):
    """Raised when image OCR is requested but the Tesseract binary is not installed."""


@dataclass
class ParsedLabCandidate:
    test_name: str
    value: float
    unit: str
    lab_range_low: Optional[float] = None
    lab_range_high: Optional[float] = None
    source_line: str = ""


_TEST_ALIASES: list[tuple[str, tuple[str, ...], str]] = [
    (
        "Fasting plasma glucose",
        ("fasting plasma glucose", "fasting glucose", "blood sugar fasting", "glucose fasting", "fpg", "fbs"),
        "mg/dL",
    ),
    (
        "2-hour post-load glucose (OGTT)",
        ("2-hour post-load glucose", "ogtt", "post-load"),
        "mg/dL",
    ),
    (
        "HbA1c",
        ("hba1c", "hb a1c", "glycated hemoglobin", "a1c"),
        "%",
    ),
]

_UNIT_PATTERN = re.compile(r"(mg/dl|mmol/l|%)", re.IGNORECASE)
_RANGE_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*[-–to]+\s*(\d+(?:\.\d+)?)")
_NUMBER_PATTERN = re.compile(r"\b(\d+(?:\.\d+)?)\b")


def _configure_tesseract() -> str:
    """Locate tesseract.exe on Windows or PATH and configure pytesseract."""
    custom_cmd = os.getenv("TESSERACT_CMD", "").strip()
    if custom_cmd and os.path.exists(custom_cmd):
        pytesseract.pytesseract.tesseract_cmd = custom_cmd
        return custom_cmd

    on_path = shutil.which("tesseract")
    if on_path:
        pytesseract.pytesseract.tesseract_cmd = on_path
        return on_path

    win_default = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(win_default):
        pytesseract.pytesseract.tesseract_cmd = win_default
        return win_default

    raise OCRUnavailableError(
        "Tesseract OCR binary was not found. Install Tesseract OCR (e.g. "
        "`winget install UB-Mannheim.TesseractOCR`) or upload a digital PDF / use Manual Add."
    )


def _ocr_pil_image(image: Image.Image) -> str:
    _configure_tesseract()
    gray = ImageOps.grayscale(image)
    return pytesseract.image_to_string(gray)


def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    """Extract raw text locally from a PDF or image file."""
    lower_name = (filename or "").lower()
    if lower_name.endswith(".pdf"):
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        pages_text = [page.get_text("text") or "" for page in doc]
        combined = "\n".join(pages_text).strip()
        if combined:
            return combined

        # Scanned PDF fallback: render pages and run Tesseract OCR
        ocr_pages: list[str] = []
        for page in doc:
            pix = page.get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            ocr_pages.append(_ocr_pil_image(img))
        return "\n".join(ocr_pages).strip()

    img = Image.open(io.BytesIO(file_bytes))
    return _ocr_pil_image(img).strip()


def _normalize_unit(raw_unit: Optional[str], default_unit: str) -> str:
    if not raw_unit:
        return default_unit
    lower = raw_unit.lower()
    if lower == "mg/dl":
        return "mg/dL"
    if lower == "mmol/l":
        return "mmol/L"
    if lower == "%":
        return "%"
    return default_unit


_UNSUPPORTED_TEST_ALIASES: list[tuple[str, tuple[str, ...]]] = [
    (
        "PPBS / Post-meal glucose",
        ("postprandial", "ppbs", "pp glucose", "post-meal", "post meal"),
    ),
]


def find_unsupported_tests(text: str) -> list[str]:
    """Return canonical labels for recognized but unsupported tests (e.g. PPBS)."""
    found: list[str] = []
    for raw_line in text.splitlines():
        lower_line = raw_line.strip().lower()
        if not lower_line:
            continue
        for label, aliases in _UNSUPPORTED_TEST_ALIASES:
            if label not in found and any(alias in lower_line for alias in aliases):
                found.append(label)
    return found


def parse_lab_values_from_text(text: str) -> list[ParsedLabCandidate]:
    """Parse known lab tests, values, units, and optional reference ranges from OCR text."""
    candidates: list[ParsedLabCandidate] = []
    seen_tests: set[str] = set()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        lower_line = line.lower()

        matched_test: Optional[tuple[str, str]] = None
        matched_alias = ""
        for canonical_name, aliases, default_unit in _TEST_ALIASES:
            for alias in aliases:
                if alias in lower_line:
                    matched_test = (canonical_name, default_unit)
                    matched_alias = alias
                    break
            if matched_test is not None:
                break

        if matched_test is None or matched_test[0] in seen_tests:
            continue

        canonical_name, default_unit = matched_test

        # Strip test-name tokens like HbA1c or 2-hour before extracting numbers
        cleaned = re.sub(r"hba1c|hb\s*a1c|2-hour|2\s*hr", " ", line, flags=re.IGNORECASE)
        range_match = _RANGE_PATTERN.search(cleaned)
        lab_low: Optional[float] = None
        lab_high: Optional[float] = None
        if range_match:
            lab_low = float(range_match.group(1))
            lab_high = float(range_match.group(2))
            cleaned_for_value = cleaned[: range_match.start()] + " " + cleaned[range_match.end() :]
        else:
            cleaned_for_value = cleaned

        num_match = _NUMBER_PATTERN.search(cleaned_for_value)
        if not num_match:
            continue

        value = float(num_match.group(1))
        unit_match = _UNIT_PATTERN.search(line)
        unit = _normalize_unit(unit_match.group(1) if unit_match else None, default_unit)

        seen_tests.add(canonical_name)
        candidates.append(
            ParsedLabCandidate(
                test_name=canonical_name,
                value=value,
                unit=unit,
                lab_range_low=lab_low,
                lab_range_high=lab_high,
                source_line=line,
            )
        )

    return candidates
