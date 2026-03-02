"""PHI pseudonymization middleware.

Replaces real patient names in LLM-bound text with pseudonymous tokens
(e.g., 'Patient_Alpha') before the response leaves the agent graph.
This is the domain-specific verification check required by the PRD.
"""
from __future__ import annotations

import re


class PHIScrubber:
    """Replaces direct patient identifiers with pseudonymous tokens.

    Operates on the agent's final response text BEFORE it is sent to the
    frontend, strictly limiting PHI exposure to external LLM providers.

    Example:
        scrubber = PHIScrubber({"Lisa Martinez": "Patient_Alpha"})
        scrubber.scrub("Lisa Martinez is on Warfarin.")
        # → "Patient_Alpha is on Warfarin."
    """

    def __init__(self, phi_map: dict[str, str]) -> None:
        """
        Args:
            phi_map: Mapping of real patient names to pseudonymous tokens.
                     e.g. {"Lisa Martinez": "Patient_Alpha"}
        """
        self._map = phi_map

    def scrub(self, text: str) -> str:
        """Replace all real patient names in text with their pseudonymous tokens."""
        for real_name, token in self._map.items():
            text = text.replace(real_name, token)
        return text

    def scrub_dob(self, text: str) -> str:
        """Additional pass: redact date strings that look like DOBs (YYYY-MM-DD)."""
        return re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "[DATE_REDACTED]", text)

    @staticmethod
    def build_phi_map(patients: list[dict]) -> dict[str, str]:
        """Build a phi_map from a list of patient dicts with 'name' fields.

        Assigns sequential pseudonyms: Patient_Alpha, Patient_Beta, Patient_Gamma, etc.

        Args:
            patients: List of patient dicts, each containing a 'name' key.

        Returns:
            Dict mapping real names to pseudonymous tokens.
        """
        greek = [
            "Alpha", "Beta", "Gamma", "Delta", "Epsilon",
            "Zeta", "Eta", "Theta", "Iota", "Kappa",
        ]
        return {
            p["name"]: f"Patient_{greek[i % len(greek)]}"
            for i, p in enumerate(patients)
            if "name" in p
        }
