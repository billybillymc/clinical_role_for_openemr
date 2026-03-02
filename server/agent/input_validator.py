"""Input sanitization helpers for clinical tool parameters."""
from __future__ import annotations

import re

_MAX_DRUG_NAME_LENGTH = 100
_MAX_PATIENT_NAME_LENGTH = 120


def sanitize_drug_name(name: str) -> str:
    """Strip non-alphabetic characters (except spaces, hyphens, digits) and cap length."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s\-]", "", name).strip()
    return cleaned[:_MAX_DRUG_NAME_LENGTH]


def sanitize_patient_name(name: str) -> str:
    """Strip non-alphabetic characters (except spaces, hyphens, apostrophes) and cap length."""
    cleaned = re.sub(r"[^a-zA-Z\s\-']", "", name).strip()
    return cleaned[:_MAX_PATIENT_NAME_LENGTH]


_MAX_ZIP_LENGTH = 10  # Supports ZIP+4 format: "12345-6789"


def sanitize_zip_code(zip_code: str) -> str:
    """Validate and sanitize a US zip code. Accepts 5-digit or ZIP+4 format."""
    cleaned = re.sub(r"[^0-9\-]", "", zip_code).strip()
    if re.match(r"^\d{5}(-\d{4})?$", cleaned):
        return cleaned
    digits_only = re.sub(r"[^0-9]", "", cleaned)
    if len(digits_only) >= 5:
        return digits_only[:5]
    return cleaned[:_MAX_ZIP_LENGTH]
