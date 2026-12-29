"""Unit normalization module backed by the unit_conversion table (Section 6)."""

from decimal import Decimal
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from core.models import TestCatalog, UnitConversion


class UnknownUnitError(ValueError):
    """Raised when a report value unit cannot be converted to the test's canonical unit."""


def convert_to_canonical(
    session: Session,
    test_id: int,
    value: float,
    from_unit: str,
) -> tuple[float, str]:
    """Convert a lab value to the test's canonical unit using unit_conversion.

    Returns (normalized_value, canonical_unit).
    Raises UnknownUnitError if the test or conversion is unknown.
    """
    test = session.get(TestCatalog, test_id)
    if test is None:
        raise UnknownUnitError(f"Unknown test_id: {test_id}")

    clean_from = from_unit.strip()
    canonical = test.canonical_unit.strip()

    if clean_from.lower() == canonical.lower():
        return round(float(value), 4), test.canonical_unit

    if clean_from.lower() == "mmol/mol" and canonical == "%":
        return round(0.0915 * float(value) + 2.15, 4), test.canonical_unit

    conversion = session.scalar(
        select(UnitConversion).where(
            UnitConversion.test_id == test_id,
            func.lower(UnitConversion.from_unit) == clean_from.lower(),
            func.lower(UnitConversion.to_unit) == canonical.lower(),
        )
    )
    if conversion is None:
        raise UnknownUnitError(
            f"Cannot convert '{from_unit}' to canonical unit '{test.canonical_unit}' for test '{test.name}'. "
            "Please check the unit on your report."
        )

    factor = float(Decimal(str(conversion.factor)))
    normalized = round(float(value) * factor, 4)
    return normalized, test.canonical_unit


def convert_unit(
    session: Session,
    test_id: int,
    value: float,
    from_unit: str,
    to_unit: str,
) -> float:
    """Convert a value between any two configured units for a test."""
    if from_unit.strip().lower() == to_unit.strip().lower():
        return round(float(value), 4)

    conversion = session.scalar(
        select(UnitConversion).where(
            UnitConversion.test_id == test_id,
            func.lower(UnitConversion.from_unit) == from_unit.strip().lower(),
            func.lower(UnitConversion.to_unit) == to_unit.strip().lower(),
        )
    )
    if conversion is None:
        raise UnknownUnitError(
            f"No conversion configured from '{from_unit}' to '{to_unit}' for test_id={test_id}."
        )
    return round(float(value) * float(conversion.factor), 4)
