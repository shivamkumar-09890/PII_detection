"""
Label definitions and utilities for PII entity recognition.
"""

from src.config import (
    LABELS,
    LABEL2ID,
    ID2LABEL,
    PII_LABELS,
    NON_PII_LABELS,
    label_is_pii,
    get_label_name,
)

# Re-export for backward compatibility
__all__ = [
    "LABELS",
    "LABEL2ID",
    "ID2LABEL",
    "PII_LABELS",
    "NON_PII_LABELS",
    "label_is_pii",
    "get_label_name",
]