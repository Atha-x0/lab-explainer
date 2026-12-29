"""Tests for local OCR text extraction and lab value parsing."""

import pymupdf

from core.ocr import extract_text_from_file, parse_lab_values_from_text


def test_parse_lab_values_from_ocr_text():
    sample_text = (
        "Patient Name: John Doe (should be ignored)\n"
        "Fasting Plasma Glucose   132 mg/dL   Ref: 70 - 100\n"
        "HbA1c                    7.2 %       4.0 - 5.6\n"
        "PPBS (Postprandial)      185 mg/dL   < 140\n"
        "2-hour post-load glucose (OGTT) 185 mg/dL\n"
    )
    parsed = parse_lab_values_from_text(sample_text)
    by_name = {item.test_name: item for item in parsed}

    assert by_name["Fasting plasma glucose"].value == 132.0
    assert by_name["Fasting plasma glucose"].unit == "mg/dL"
    assert by_name["Fasting plasma glucose"].lab_range_low == 70.0
    assert by_name["Fasting plasma glucose"].lab_range_high == 100.0

    assert by_name["HbA1c"].value == 7.2
    assert by_name["HbA1c"].unit == "%"
    assert by_name["HbA1c"].lab_range_low == 4.0
    assert by_name["HbA1c"].lab_range_high == 5.6

    assert by_name["2-hour post-load glucose (OGTT)"].value == 185.0
    assert by_name["2-hour post-load glucose (OGTT)"].unit == "mg/dL"


def test_extract_text_from_digital_pdf():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Fasting Glucose: 112 mg/dL\nHbA1c: 6.1 %\n")
    pdf_bytes = doc.tobytes()

    text = extract_text_from_file(pdf_bytes, "sample_report.pdf")
    parsed = parse_lab_values_from_text(text)
    assert len(parsed) == 2
    assert parsed[0].test_name == "Fasting plasma glucose"
    assert parsed[0].value == 112.0
    assert parsed[1].test_name == "HbA1c"
    assert parsed[1].value == 6.1
