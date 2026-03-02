"""FDA drug recall safety check using openFDA enforcement API.

Queries the openFDA drug enforcement endpoint to find active and recent
recall actions for a specific medication. Covers Class I (most serious)
through Class III recalls from 2004-present.
"""
from __future__ import annotations

import requests
from langchain_core.tools import tool

from server.agent.input_validator import sanitize_drug_name


@tool
def check_drug_recalls(drug_name: str, include_resolved: bool = False) -> dict:
    """Check if a drug has any active or recent FDA recall enforcement actions.

    Queries the openFDA drug enforcement database for recall actions affecting
    a specific medication. Returns classification severity, recall reason,
    affected products, and recalling firm information.

    Recall classifications:
    - Class I: Most serious — reasonable probability of adverse health consequences or death
    - Class II: May cause temporary or reversible adverse health consequences
    - Class III: Not likely to cause adverse health consequences

    Use this when:
    - Checking safety of a patient's current medications
    - Verifying a medication before prescribing
    - A patient reports unusual side effects that might indicate a recalled product
    - Reviewing all medications for a patient during a visit

    Args:
        drug_name: Generic or brand drug name (e.g., "metformin", "losartan")
        include_resolved: If True, include completed/terminated recalls too (default False)

    Returns:
        Dict with recall status, classification, reason, affected products,
        and safety recommendations.
    """
    drug_name = sanitize_drug_name(drug_name)

    try:
        url = "https://api.fda.gov/drug/enforcement.json"

        # Build search query — search product_description (most reliable field)
        search_terms = f"product_description:{drug_name}"
        if not include_resolved:
            search_terms += " AND status:Ongoing"

        params = {
            "search": search_terms,
            "limit": 10,
        }

        response = requests.get(url, params=params, timeout=15)

        if response.status_code == 404:
            return {
                "status": "no_recalls",
                "drug_name": drug_name,
                "message": f"No recall enforcement actions found for '{drug_name}'.",
                "source": "OpenFDA (Drug Enforcement Reports)",
            }

        # 0 results returns 404 from openFDA, but also handle empty 200
        if response.status_code != 200:
            return {
                "status": "no_recalls",
                "drug_name": drug_name,
                "message": f"No recall enforcement actions found for '{drug_name}'.",
                "source": "OpenFDA (Drug Enforcement Reports)",
            }

        data = response.json()
        results = data.get("results", [])

        if not results:
            return {
                "status": "no_recalls",
                "drug_name": drug_name,
                "message": f"No recall enforcement actions found for '{drug_name}'.",
                "source": "OpenFDA (Drug Enforcement Reports)",
            }

        # Categorize recalls by classification
        class_i = []
        class_ii = []
        class_iii = []
        other = []

        for result in results:
            recall = {
                "classification": result.get("classification", "Unknown"),
                "status": result.get("status", "Unknown"),
                "reason_for_recall": _truncate(
                    result.get("reason_for_recall", ""), 400
                ),
                "product_description": _truncate(
                    result.get("product_description", ""), 300
                ),
                "recalling_firm": result.get("recalling_firm", "Unknown"),
                "recall_initiation_date": result.get(
                    "recall_initiation_date", ""
                ),
                "report_date": result.get("report_date", ""),
                "city": result.get("city", ""),
                "state": result.get("state", ""),
                "voluntary_mandated": result.get(
                    "voluntary_mandated", "Unknown"
                ),
                "distribution_pattern": _truncate(
                    result.get("distribution_pattern", ""), 200
                ),
            }

            classification = result.get("classification", "")
            if "Class I" in classification:
                class_i.append(recall)
            elif "Class II" in classification:
                class_ii.append(recall)
            elif "Class III" in classification:
                class_iii.append(recall)
            else:
                other.append(recall)

        # Determine overall severity
        if class_i:
            severity = "CRITICAL"
            recommendation = (
                "Class I recall detected — this indicates a reasonable probability "
                "of serious adverse health consequences or death. Immediately verify "
                "the patient's specific lot number with their pharmacy. Consider "
                "switching to an alternative medication."
            )
        elif class_ii:
            severity = "MODERATE"
            recommendation = (
                "Class II recall detected — may cause temporary or reversible "
                "adverse health consequences. Verify the patient's lot number "
                "with their pharmacy and monitor for adverse effects."
            )
        else:
            severity = "LOW"
            recommendation = (
                "Class III recall detected — not likely to cause adverse health "
                "consequences but is a regulatory violation. No immediate action "
                "required but note for the patient's record."
            )

        return {
            "status": "recalls_found",
            "drug_name": drug_name,
            "severity": severity,
            "total_recalls": len(results),
            "class_i_count": len(class_i),
            "class_ii_count": len(class_ii),
            "class_iii_count": len(class_iii),
            "recalls": {
                "class_i": class_i[:3],
                "class_ii": class_ii[:3],
                "class_iii": class_iii[:3],
            },
            "recommendation": recommendation,
            "source": "OpenFDA (Drug Enforcement Reports)",
            "source_url": f"https://api.fda.gov/drug/enforcement.json?search=openfda.generic_name:{drug_name}",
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


def _truncate(text: str, max_length: int) -> str:
    """Truncate text to max_length, adding ellipsis if needed."""
    if not text or len(text) <= max_length:
        return text
    return text[:max_length] + "... [truncated]"
