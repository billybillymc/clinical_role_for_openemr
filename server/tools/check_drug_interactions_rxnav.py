"""RxNav API integration for drug interaction checking.

Uses the NIH RxNav API to check drug-drug interactions in real-time.
Provides deterministic, ground-truth data from the National Library of Medicine.

NOTE: As of 2026, the RxNav interaction endpoints appear to be deprecated or unavailable.
This tool will attempt to use the API but gracefully falls back with helpful messages.
The hybrid tool (check_drug_interactions_hybrid) automatically falls back to local database.
"""
from __future__ import annotations

import requests
from langchain_core.tools import tool
from typing import Optional, List


@tool
def check_drug_interactions_rxnav(drug_name: str, active_medications: List[str]) -> dict:
    """Check drug-drug interactions using NIH RxNav API.
    
    This queries the RxNav database for known interactions between a new drug
    and a list of active medications. Provides deterministic, ground-truth data
    from the National Library of Medicine.
    
    USE THIS TOOL FOR:
    - General drug interaction questions (e.g., "Is metformin safe with aspirin?")
    - Patient-independent queries where you just need to check two drugs
    - When you need authoritative NIH data without patient context
    
    Args:
        drug_name: The new drug to check (e.g., "aspirin", "warfarin", "metformin")
        active_medications: List of medications to check against (e.g., ["aspirin"], ["lisinopril", "metformin"])
    
    Example:
        For "Is metformin safe with aspirin?", use:
        drug_name="metformin", active_medications=["aspirin"]
    
    Returns:
        Dict with status, interactions found, severity, and recommendations
    """
    try:
        # Get RxCUI for the new drug
        new_drug_rxcui = _get_rxcui(drug_name)
        if not new_drug_rxcui:
            return {
                "status": "error",
                "drug_name": drug_name,
                "error": f"Drug '{drug_name}' not found in RxNorm database. Verify spelling.",
            }
        
        # Query RxNav for all interactions with this drug
        interaction_url = "https://rxnav.nlm.nih.gov/REST/interaction/interaction.json"
        params = {
            "rxcui": new_drug_rxcui
            # Note: sources parameter can be added if needed, e.g., "sources": "ONCHigh"
        }
        
        response = requests.get(interaction_url, params=params, timeout=15)
        
        # Handle 404 - RxNav interaction endpoint may be deprecated
        if response.status_code == 404:
            return {
                "status": "error",
                "error": "RxNav interaction endpoint currently unavailable. Use check_drug_interactions_hybrid for automatic fallback to local database.",
                "drug_name": new_drug_rxcui,
                "suggestion": "The RxNav interaction API endpoints may be deprecated. Use the hybrid tool instead."
            }
        
        response.raise_for_status()
        data = response.json()
        
        # Parse interactions and match against active meds
        found_interactions = []
        
        if "interactionTypeGroup" in data:
            for group in data.get("interactionTypeGroup", []):
                for interaction_type in group.get("interactionType", []):
                    for pair in interaction_type.get("interactionPair", []):
                        # Get the interacting drug name
                        interaction_concepts = pair.get("interactionConcept", [])
                        if len(interaction_concepts) >= 2:
                            # The second concept is usually the interacting drug
                            interacting_drug_name = interaction_concepts[1].get("minConceptItem", {}).get("name", "").lower()
                        else:
                            continue
                        
                        # Check if this interaction matches any active med
                        for active_med in active_medications:
                            active_med_lower = active_med.lower()
                            # Check for substring match in either direction
                            if (active_med_lower in interacting_drug_name or 
                                interacting_drug_name in active_med_lower or
                                _fuzzy_drug_match(active_med_lower, interacting_drug_name)):
                                found_interactions.append({
                                    "interacting_drug": active_med,
                                    "severity": pair.get("severity", "N/A"),
                                    "description": pair.get("description", "No description available"),
                                })
        
        if not found_interactions:
            return {
                "status": "no_interactions",
                "drug_name": drug_name,
                "message": f"No known interactions found between {drug_name} and active medications.",
                "source": "RxNav (NIH)",
            }
        
        # Determine worst severity
        severity_map = {"high": 3, "moderate": 2, "low": 1, "n/a": 0}
        worst_severity = max(
            (severity_map.get(i["severity"].lower(), 0) for i in found_interactions),
            default=0
        )
        severity_label = ["N/A", "LOW", "MODERATE", "HIGH"][worst_severity]
        
        return {
            "status": "interactions_found",
            "drug_name": drug_name,
            "severity": severity_label,
            "interactions": found_interactions,
            "interaction_count": len(found_interactions),
            "source": "RxNav (NIH)",
            "recommendation": _generate_recommendation(severity_label),
        }
        
    except requests.exceptions.Timeout:
        return {
            "status": "error",
            "error": "RxNav API timeout. Try again or use local interaction database.",
        }
    except requests.exceptions.RequestException as e:
        return {
            "status": "error",
            "error": f"RxNav API error: {str(e)}",
        }
    except Exception as e:
        return {
            "status": "error",
            "error": f"Unexpected error: {str(e)}",
        }


def _get_rxcui(drug_name: str) -> Optional[str]:
    """Get RxCUI (RxNorm Concept Unique Identifier) for a drug name.
    
    Args:
        drug_name: Generic or brand name of drug
        
    Returns:
        RxCUI string or None if not found
    """
    try:
        url = "https://rxnav.nlm.nih.gov/REST/rxcui.json"
        params = {"name": drug_name}
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        # Extract first RxCUI from response
        if "idGroup" in data and "rxnormId" in data["idGroup"]:
            rxcui_list = data["idGroup"]["rxnormId"]
            if rxcui_list:
                return rxcui_list[0]
        return None
    except Exception:
        return None


def _fuzzy_drug_match(drug1: str, drug2: str) -> bool:
    """Check if two drug names are likely the same drug (handle generic/brand variants)."""
    # Remove common suffixes and compare core names
    common_suffixes = [" hydrochloride", " sodium", " hcl", " er", " xl", " xr"]
    for suffix in common_suffixes:
        drug1 = drug1.replace(suffix, "")
        drug2 = drug2.replace(suffix, "")
    
    # Check if either is a substring of the other (min 4 chars to avoid false positives)
    if len(drug1) >= 4 and len(drug2) >= 4:
        return drug1 in drug2 or drug2 in drug1
    return False


def _generate_recommendation(severity: str) -> str:
    """Generate clinical recommendation based on severity."""
    recommendations = {
        "HIGH": "AVOID combination. Consider alternative medications. If combination is essential, close monitoring required.",
        "MODERATE": "Use with caution. Monitor patient closely for adverse effects. Consider dose adjustment.",
        "LOW": "Monitor patient. Interaction is documented but typically manageable.",
        "N/A": "Insufficient data to assess interaction risk.",
    }
    return recommendations.get(severity, "Consult drug reference for guidance.")
