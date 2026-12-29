"""Shared constants for Module 2 (Chest X-ray photograph analysis, Version 3)."""

from typing import Final

# Internal DB / UI finding names (must match sql/schema.sql CHECK constraint)
FINDING_NAMES: Final[tuple[str, ...]] = (
    "cardiomegaly",
    "pleural effusion",
    "consolidation",
)

# Corresponding CheXpert / CheXphoto CSV label columns
CHEXPERT_LABEL_COLUMNS: Final[tuple[str, ...]] = (
    "Cardiomegaly",
    "Pleural Effusion",
    "Consolidation",
)

# Decision labels (must match sql/schema.sql image_finding CHECK constraint)
DECISION_FLAG: Final[str] = "flag"
DECISION_NOT_FLAGGED: Final[str] = "not_flagged"
DECISION_UNCERTAIN: Final[str] = "uncertain"

# Image preprocessing defaults (V3 Section 5)
DEFAULT_IMAGE_SIZE: Final[int] = 320
IMAGENET_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)
