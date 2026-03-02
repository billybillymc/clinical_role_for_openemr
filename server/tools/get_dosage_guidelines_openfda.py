"""OpenFDA API integration for drug dosage and prescribing information.

Uses the FDA Drug Label API to retrieve official prescribing information,
dosage guidelines, warnings, and contraindications.
"""
from __future__ import annotations

import requests
from langchain_core.tools import tool

from server.agent.input_validator import sanitize_drug_name


@tool
def get_dosage_guidelines_openfda(drug_name: str) -> dict:
    """Retrieve FDA-approved dosage and administration guidelines.
    
    Queries the OpenFDA drug label database for official prescribing information.
    This provides ground-truth data for dosage verification and clinical decision support.
    
    Args:
        drug_name: Generic drug name (e.g., "metformin", "lisinopril")
    
    Returns:
        Dict with dosage information, indications, warnings, and contraindications
    """
    drug_name = sanitize_drug_name(drug_name)
    try:
        url = "https://api.fda.gov/drug/label.json"
        params = {
            "search": f'openfda.generic_name:"{drug_name}"',
            "limit": 1
        }
        
        response = requests.get(url, params=params, timeout=15)
        
        # Handle 404 specially (drug not found)
        if response.status_code == 404:
            return {
                "status": "not_found",
                "drug_name": drug_name,
                "error": f"No FDA label found for '{drug_name}'. Verify generic name spelling.",
                "suggestion": "Try searching by brand name or consult a drug reference.",
            }
        
        response.raise_for_status()
        data = response.json()
        
        if "results" not in data or len(data["results"]) == 0:
            return {
                "status": "not_found",
                "drug_name": drug_name,
                "error": f"No FDA label found for '{drug_name}'. Verify generic name spelling.",
                "suggestion": "Try searching by brand name or consult a drug reference.",
            }
        
        result = data["results"][0]
        openfda = result.get("openfda", {})
        
        # Extract key fields (truncate to avoid token bloat)
        return {
            "status": "found",
            "drug_name": drug_name,
            "brand_names": openfda.get("brand_name", ["Not available"])[:3],
            "manufacturer": openfda.get("manufacturer_name", ["Not available"])[0] if openfda.get("manufacturer_name") else "Not available",
            "dosage_and_administration": _truncate(result.get("dosage_and_administration", ["Not available in label"])[0], 1000),
            "indications_and_usage": _truncate(result.get("indications_and_usage", ["Not available in label"])[0], 800),
            "warnings": _truncate(result.get("warnings", result.get("warnings_and_cautions", ["Not available in label"]))[0], 800),
            "contraindications": _truncate(result.get("contraindications", ["Not available in label"])[0], 500),
            "drug_interactions": _truncate(result.get("drug_interactions", ["See full prescribing information"])[0], 600),
            "source": "OpenFDA (FDA Drug Labels)",
            "source_url": f"https://api.fda.gov/drug/label.json?search=openfda.generic_name:{drug_name}",
        }
        
    except requests.exceptions.Timeout:
        return {
            "status": "error",
            "error": "OpenFDA API timeout. Try again later.",
        }
    except requests.exceptions.RequestException as e:
        return {
            "status": "error",
            "error": f"OpenFDA API error: {str(e)}",
        }
    except Exception as e:
        return {
            "status": "error",
            "error": f"Unexpected error: {str(e)}",
        }


def _truncate(text: str, max_length: int) -> str:
    """Truncate text to max_length, adding ellipsis if needed."""
    if not text or text == "Not available in label":
        return text
    if len(text) <= max_length:
        return text
    return text[:max_length] + "... [truncated]"
