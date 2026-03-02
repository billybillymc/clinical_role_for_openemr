"""Domain-specific constraints for clinical safety validation."""
from __future__ import annotations

import re

# Maximum daily dosage limits for common drugs (mg)
# Source: FDA prescribing information
MAX_DAILY_DOSAGE: dict[str, float] = {
    "acetaminophen": 4000,
    "ibuprofen": 3200,
    "aspirin": 4000,
    "metformin": 2550,
    "lisinopril": 80,
    "atorvastatin": 80,
    "simvastatin": 80,
    "warfarin": 10,
    "levothyroxine": 0.3,  # 300mcg = 0.3mg
    "amoxicillin": 3000,
    "omeprazole": 40,
}

_DOSAGE_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:mg|milligrams?)\s+(?:of\s+)?(\w+)", re.IGNORECASE
)


def check_dosage_mentions(text: str) -> list[str]:
    """Scan response text for dosage mentions that exceed known limits.

    Returns a list of warning strings for any violations found.
    """
    warnings: list[str] = []
    for match in _DOSAGE_PATTERN.finditer(text):
        amount = float(match.group(1))
        drug = match.group(2).lower()
        limit = MAX_DAILY_DOSAGE.get(drug)
        if limit and amount > limit:
            warnings.append(
                f"DOSAGE WARNING: {amount}mg of {drug} exceeds max daily limit of {limit}mg"
            )
    return warnings
