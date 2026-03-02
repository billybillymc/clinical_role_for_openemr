"""Specialty tool router — meta-tool that dispatches to less-frequently-used tools.

Keeps the primary tool count low (8 tools bound to Gemini) while providing
access to the full set of specialty tools through a single dispatch point.
"""
from __future__ import annotations

import json
import logging

from langchain_core.tools import tool

logger = logging.getLogger(__name__)

# ── Lazy imports to avoid circular dependencies ──────────────────────────────

_SPECIALTY_TOOLS: dict | None = None


def _get_specialty_tools() -> dict:
    """Lazy-load specialty tool functions to avoid import-time issues."""
    global _SPECIALTY_TOOLS
    if _SPECIALTY_TOOLS is not None:
        return _SPECIALTY_TOOLS

    from server.tools.analyze_preventive_care_gaps import analyze_preventive_care_gaps
    from server.tools.biosphere_threat_scanner import biosphere_threat_scanner
    from server.tools.check_drug_recalls import check_drug_recalls
    from server.tools.check_drug_shortage import check_drug_shortage
    from server.tools.get_dosage_guidelines_openfda import get_dosage_guidelines_openfda
    from server.tools.search_clinical_trials import search_clinical_trials

    _SPECIALTY_TOOLS = {
        "get_dosage_guidelines": get_dosage_guidelines_openfda,
        "analyze_preventive_care": analyze_preventive_care_gaps,
        "search_clinical_trials": search_clinical_trials,
        "check_drug_shortage": check_drug_shortage,
        "check_drug_recalls": check_drug_recalls,
        "biosphere_threat_scanner": biosphere_threat_scanner,
    }
    return _SPECIALTY_TOOLS


@tool
def use_specialty_tool(tool_name: str, arguments: str) -> dict:
    """Access specialty clinical tools not in the core toolset.

    This tool dispatches to less-frequently-used but important clinical tools.
    Call this when you need one of the following capabilities:

    AVAILABLE SPECIALTY TOOLS:

    1. "get_dosage_guidelines" — Get FDA-approved dosage and prescribing information
       Arguments (JSON): {"drug_name": "metformin"}

    2. "analyze_preventive_care" — Check for overdue screenings and preventive care gaps
       Arguments (JSON): {"patient_id": "12345"}

    3. "search_clinical_trials" — Find actively recruiting clinical trials for a condition
       Arguments (JSON): {"condition": "non-small cell lung cancer", "location": "New York", "age": "65"}
       Optional fields: location, age, sex, phase, max_results

    4. "check_drug_shortage" — Check FDA enforcement actions that may affect drug supply
       Arguments (JSON): {"drug_name": "amoxicillin"}

    5. "check_drug_recalls" — Check for active FDA drug recall enforcement actions
       Arguments (JSON): {"drug_name": "metformin", "include_resolved": false}

    6. "biosphere_threat_scanner" — Scan space weather and air quality for clinical risk factors.
       Works WITHOUT a zip code (space weather is always returned; only AQI needs a zip).
       Arguments (JSON): {"conditions": "asthma,migraine"} or {"zip_code": "90210", "conditions": "asthma,migraine"}
       Optional fields: zip_code (US zip for AQI), conditions (comma-separated patient conditions)

    Args:
        tool_name: Name of the specialty tool to call (e.g., "search_clinical_trials")
        arguments: JSON string of arguments for the tool (e.g., '{"condition": "lung cancer"}')

    Returns:
        The result from the specialty tool, or an error if the tool name is invalid.
    """
    specialty_tools = _get_specialty_tools()

    if tool_name not in specialty_tools:
        available = ", ".join(sorted(specialty_tools.keys()))
        return {
            "status": "error",
            "error": f"Unknown specialty tool: '{tool_name}'. Available tools: {available}",
        }

    # Parse arguments
    try:
        args = json.loads(arguments) if isinstance(arguments, str) else arguments
    except json.JSONDecodeError as e:
        return {
            "status": "error",
            "error": f"Invalid JSON in arguments: {str(e)}",
            "hint": "Arguments must be a valid JSON string, e.g., '{\"drug_name\": \"metformin\"}'",
        }

    if not isinstance(args, dict):
        return {
            "status": "error",
            "error": "Arguments must be a JSON object (dict), not a list or scalar.",
        }

    # Dispatch to the specialty tool
    try:
        tool_func = specialty_tools[tool_name]
        result = tool_func.invoke(args)
        return result
    except Exception as e:
        logger.exception(f"Specialty tool '{tool_name}' failed")
        return {
            "status": "error",
            "error": f"Specialty tool '{tool_name}' failed: {str(e)}",
        }
