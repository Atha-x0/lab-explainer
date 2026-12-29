"""Export 60 synthetic lab cases (including all boundaries) to CSV for clinician review.

expected_flag is intentionally left blank and NOT filled from the rule engine.
"""

import csv
from pathlib import Path

from sqlalchemy import select

from core.db import create_db_engine, get_session_factory
from core.models import TestCatalog

OUTPUT_CSV = Path(__file__).resolve().parent / "synthetic_cases_for_review.csv"


def export_cases(output_path: Path = OUTPUT_CSV) -> int:
    engine = create_db_engine()
    SessionLocal = get_session_factory(engine)
    with SessionLocal() as session:
        tests = {t.name: t for t in session.scalars(select(TestCatalog)).all()}

    # 60 synthetic cases including all key boundaries (Glucose 99,100,125,126; HbA1c 5.6,5.7,6.4,6.5)
    raw_cases = [
        # Fasting plasma glucose (16 cases, including boundaries 99, 100, 125, 126)
        ("Fasting plasma glucose", 55.0, "mg/dL", "any", 35),
        ("Fasting plasma glucose", 69.0, "mg/dL", "any", 40),
        ("Fasting plasma glucose", 70.0, "mg/dL", "any", 28),
        ("Fasting plasma glucose", 85.0, "mg/dL", "male", 32),
        ("Fasting plasma glucose", 99.0, "mg/dL", "female", 45),
        ("Fasting plasma glucose", 100.0, "mg/dL", "any", 50),
        ("Fasting plasma glucose", 110.0, "mg/dL", "male", 38),
        ("Fasting plasma glucose", 125.0, "mg/dL", "female", 55),
        ("Fasting plasma glucose", 126.0, "mg/dL", "any", 60),
        ("Fasting plasma glucose", 140.0, "mg/dL", "male", 48),
        ("Fasting plasma glucose", 180.0, "mg/dL", "female", 62),
        ("Fasting plasma glucose", 220.0, "mg/dL", "any", 70),
        ("Fasting plasma glucose", 260.0, "mg/dL", "male", 52),
        ("Fasting plasma glucose", 5.5, "mmol/L", "any", 35),
        ("Fasting plasma glucose", 6.9, "mmol/L", "female", 42),
        ("Fasting plasma glucose", 7.2, "mmol/L", "male", 58),
        # HbA1c (14 cases, including boundaries 5.6, 5.7, 6.4, 6.5)
        ("HbA1c", 4.8, "%", "any", 25),
        ("HbA1c", 5.2, "%", "female", 33),
        ("HbA1c", 5.6, "%", "male", 40),
        ("HbA1c", 5.7, "%", "any", 44),
        ("HbA1c", 6.0, "%", "female", 50),
        ("HbA1c", 6.4, "%", "male", 55),
        ("HbA1c", 6.5, "%", "any", 60),
        ("HbA1c", 7.2, "%", "female", 48),
        ("HbA1c", 8.1, "%", "male", 65),
        ("HbA1c", 9.5, "%", "any", 72),
        ("HbA1c", 10.8, "%", "female", 58),
        ("HbA1c", 38.0, "mmol/mol", "any", 36),
        ("HbA1c", 42.0, "mmol/mol", "male", 45),
        ("HbA1c", 55.0, "mmol/mol", "female", 53),
        # SGPT (ALT) (6 cases)
        ("SGPT (ALT)", 18.0, "U/L", "any", 30),
        ("SGPT (ALT)", 35.0, "U/L", "male", 40),
        ("SGPT (ALT)", 45.0, "U/L", "female", 35),
        ("SGPT (ALT)", 68.0, "U/L", "any", 50),
        ("SGPT (ALT)", 120.0, "U/L", "male", 55),
        ("SGPT (ALT)", 250.0, "U/L", "female", 60),
        # SGOT (AST) (6 cases)
        ("SGOT (AST)", 20.0, "U/L", "any", 28),
        ("SGOT (AST)", 38.0, "U/L", "male", 42),
        ("SGOT (AST)", 55.0, "U/L", "female", 47),
        ("SGOT (AST)", 95.0, "U/L", "any", 58),
        ("SGOT (AST)", 160.0, "U/L", "male", 64),
        ("SGOT (AST)", 310.0, "U/L", "female", 70),
        # Total Bilirubin (6 cases)
        ("Total Bilirubin", 0.4, "mg/dL", "any", 30),
        ("Total Bilirubin", 0.9, "mg/dL", "male", 38),
        ("Total Bilirubin", 1.2, "mg/dL", "female", 44),
        ("Total Bilirubin", 1.8, "mg/dL", "any", 52),
        ("Total Bilirubin", 3.2, "mg/dL", "male", 60),
        ("Total Bilirubin", 5.5, "mg/dL", "female", 66),
        # Direct Bilirubin (4 cases)
        ("Direct Bilirubin", 0.1, "mg/dL", "any", 32),
        ("Direct Bilirubin", 0.3, "mg/dL", "male", 45),
        ("Direct Bilirubin", 0.8, "mg/dL", "female", 54),
        ("Direct Bilirubin", 2.1, "mg/dL", "any", 63),
        # Alkaline Phosphatase (ALP) (4 cases)
        ("Alkaline Phosphatase (ALP)", 65.0, "U/L", "any", 34),
        ("Alkaline Phosphatase (ALP)", 110.0, "U/L", "male", 46),
        ("Alkaline Phosphatase (ALP)", 165.0, "U/L", "female", 57),
        ("Alkaline Phosphatase (ALP)", 290.0, "U/L", "any", 68),
        # Serum Albumin (4 cases)
        ("Serum Albumin", 2.8, "g/dL", "any", 65),
        ("Serum Albumin", 3.5, "g/dL", "male", 50),
        ("Serum Albumin", 4.2, "g/dL", "female", 35),
        ("Serum Albumin", 5.1, "g/dL", "any", 28),
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["test_id", "test_name", "input_value", "unit", "sex", "age", "lab_range_low", "lab_range_high", "expected_flag", "reviewed_by"])
        for name, val, unit, sex, age in raw_cases:
            t = tests.get(name)
            if t is None:
                continue
            sex_code = {"male": "M", "female": "F"}.get(sex, sex)
            writer.writerow([t.test_id, t.name, val, unit, sex_code, age, "", "", "", ""])
            written += 1
    return written


if __name__ == "__main__":
    count = export_cases()
    print(f"Exported {count} synthetic cases to {OUTPUT_CSV}")
