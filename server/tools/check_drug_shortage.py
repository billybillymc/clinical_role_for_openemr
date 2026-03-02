"""FDA drug shortage awareness check.

Uses the openFDA enforcement API to detect active recall enforcement actions
that may affect drug supply, and provides shortage awareness context.
"""
from __future__ import annotations

import re

import requests
from langchain_core.tools import tool

from server.agent.input_validator import sanitize_drug_name


@tool
def check_drug_shortage(drug_name: str) -> dict:
    """Check for active FDA enforcement actions that may indicate drug supply issues.

    Queries the openFDA drug enforcement database for ongoing recall/enforcement
    actions on a medication that could affect its availability. Also flags
    supply-related concerns from the FDA enforcement database.

    This is useful when:
    - Prescribing a medication and wanting to verify availability
    - A patient reports difficulty obtaining a medication
    - Proactively checking a patient's active medications for supply risks

    Args:
        drug_name: Generic or brand drug name (e.g., "amoxicillin", "metformin")

    Returns:
        Dict with shortage/supply status, any active enforcement actions,
        and recommendations for alternatives if supply is affected.
    """
    drug_name = sanitize_drug_name(drug_name)

    try:
        # Query openFDA enforcement for active (Ongoing) actions on this drug
        url = "https://api.fda.gov/drug/enforcement.json"
        params = {
            "search": f"product_description:{drug_name} AND status:Ongoing",
            "limit": 5,
        }

        response = requests.get(url, params=params, timeout=15)

        ongoing_actions = []
        if response.status_code == 200:
            data = response.json()
            for result in data.get("results", []):
                desc = result.get("product_description", "")
                if not _is_primary_product(drug_name, desc):
                    continue
                ongoing_actions.append({
                    "classification": result.get("classification", "Unknown"),
                    "status": result.get("status", "Unknown"),
                    "reason": _truncate(result.get("reason_for_recall", ""), 300),
                    "product_description": _truncate(desc, 200),
                    "recalling_firm": result.get("recalling_firm", "Unknown"),
                    "recall_initiation_date": result.get(
                        "recall_initiation_date", ""
                    ),
                    "voluntary_mandated": result.get(
                        "voluntary_mandated", "Unknown"
                    ),
                })

        # Also check for recently terminated/completed actions that may have
        # caused supply disruption
        params_recent = {
            "search": f"product_description:{drug_name}",
            "limit": 3,
        }

        recent_response = requests.get(url, params=params_recent, timeout=15)
        recent_actions = []
        if recent_response.status_code == 200:
            recent_data = recent_response.json()
            for result in recent_data.get("results", [])[:3]:
                desc = result.get("product_description", "")
                if result.get("status") != "Ongoing" and _is_primary_product(drug_name, desc):
                    recent_actions.append({
                        "classification": result.get("classification", "Unknown"),
                        "status": result.get("status", "Unknown"),
                        "reason": _truncate(
                            result.get("reason_for_recall", ""), 200
                        ),
                        "recall_initiation_date": result.get(
                            "recall_initiation_date", ""
                        ),
                    })

        # Build response
        if ongoing_actions:
            severity = _assess_supply_risk(ongoing_actions)
            return {
                "status": "supply_alert",
                "drug_name": drug_name,
                "severity": severity,
                "active_enforcement_actions": len(ongoing_actions),
                "actions": ongoing_actions,
                "message": (
                    f"There are {len(ongoing_actions)} active FDA enforcement "
                    f"action(s) affecting {drug_name}. This may impact availability "
                    f"at some pharmacies."
                ),
                "recommendation": (
                    "Verify availability with the patient's pharmacy before "
                    "prescribing. Consider therapeutic alternatives if supply "
                    "is disrupted."
                ),
                "source": "OpenFDA (Drug Enforcement Reports)",
            }
        elif recent_actions:
            return {
                "status": "recent_activity",
                "drug_name": drug_name,
                "message": (
                    f"No active enforcement actions for {drug_name}, but there "
                    f"are {len(recent_actions)} recent completed/terminated "
                    f"action(s) that may have caused temporary supply disruption."
                ),
                "recent_actions": recent_actions,
                "recommendation": "Supply should be stable. Monitor if patient reports difficulty obtaining medication.",
                "source": "OpenFDA (Drug Enforcement Reports)",
            }
        else:
            return {
                "status": "no_alerts",
                "drug_name": drug_name,
                "message": (
                    f"No active FDA enforcement actions found for {drug_name}. "
                    f"No known supply disruptions from enforcement data."
                ),
                "note": (
                    "This checks FDA enforcement/recall data. For the full FDA "
                    "Drug Shortage Database, consult www.accessdata.fda.gov/scripts/drugshortages/"
                ),
                "source": "OpenFDA (Drug Enforcement Reports)",
            }

    except requests.exceptions.Timeout:
        return {
            "status": "error",
            "error": "OpenFDA API timeout. Try again later.",
            "source": "OpenFDA (Drug Enforcement Reports)",
        }
    except requests.exceptions.RequestException as e:
        return {
            "status": "error",
            "error": f"OpenFDA API error: {str(e)}",
            "source": "OpenFDA (Drug Enforcement Reports)",
        }
    except Exception as e:
        return {
            "status": "error",
            "error": f"Unexpected error: {str(e)}",
            "source": "OpenFDA (Drug Enforcement Reports)",
        }


def _is_primary_product(drug_name: str, product_description: str) -> bool:
    """Check if drug_name is the primary product, not just a combo component.

    Filters out combination products like "Acetaminophen and Hydrocodone"
    when the query is for "acetaminophen" alone.
    """
    desc_lower = product_description.lower()
    drug_lower = drug_name.lower()

    if drug_lower not in desc_lower:
        return False

    # Check for combination product indicators around the drug name
    # e.g., "Acetaminophen and Hydrocodone", "Acetaminophen/Codeine"
    combo_pattern = re.compile(
        rf"{re.escape(drug_lower)}\s+and\s+\w|"
        rf"\w+\s+and\s+{re.escape(drug_lower)}|"
        rf"{re.escape(drug_lower)}\s*/\s*\w|"
        rf"\w+\s*/\s*{re.escape(drug_lower)}",
        re.IGNORECASE,
    )
    if combo_pattern.search(desc_lower):
        return False

    return True


def _assess_supply_risk(actions: list[dict]) -> str:
    """Assess overall supply risk from enforcement actions."""
    for action in actions:
        classification = action.get("classification", "")
        if "Class I" in classification:
            return "HIGH"
        if "Class II" in classification:
            return "MODERATE"
    return "LOW"


def _truncate(text: str, max_length: int) -> str:
    """Truncate text to max_length, adding ellipsis if needed."""
    if not text or len(text) <= max_length:
        return text
    return text[:max_length] + "... [truncated]"
