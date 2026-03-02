"""Hybrid drug interaction checker combining RxNav API with local database.

This tool uses RxNav as the primary source for drug interactions, with fallback
to the local JSON database if the API is unavailable. Also checks for allergy
cross-reactivity.
"""
from __future__ import annotations

from langchain_core.tools import tool

from server.data_layer import get_ehr_provider
from server.tools.check_drug_interactions_rxnav import check_drug_interactions_rxnav


@tool
def check_drug_interactions_hybrid(patient_id: str, new_drug: str) -> dict:
    """Check drug interactions using BOTH RxNav API and local database.
    
    This hybrid approach:
    1. Retrieves patient's active medications from local EHR
    2. Queries RxNav for real-time interaction data
    3. Falls back to local JSON if RxNav fails
    4. Also checks for allergy cross-reactivity
    
    Args:
        patient_id: Patient identifier (e.g., "PAT-001")
        new_drug: Drug name to check (e.g., "Aspirin")
    
    Returns:
        Combined interaction results from multiple sources
    """
    # Get patient data from EHR provider
    _ehr = get_ehr_provider()
    patient_result = _ehr.get_clinical_history(patient_id)
    
    if patient_result.error:
        return {
            "status": "error",
            "error": f"Patient not found: {patient_result.error}"
        }
    
    active_meds = [med.name for med in patient_result.active_medications]
    allergies = patient_result.allergies
    
    # Check for allergy warnings first
    allergy_warning = _check_allergy_match(new_drug.lower(), allergies)
    
    # Try RxNav first
    try:
        rxnav_result = check_drug_interactions_rxnav.invoke({
            "drug_name": new_drug,
            "active_medications": active_meds
        })
        
        # If RxNav succeeds, use it
        if rxnav_result.get("status") in ["interactions_found", "no_interactions"]:
            return {
                **rxnav_result,
                "patient_id": patient_id,
                "active_medications": active_meds,
                "allergies": allergies,
                "allergy_warning": allergy_warning,
            }
    except Exception as e:
        # RxNav failed, will fall back to local
        pass
    
    # Fallback to local JSON
    local_result = _ehr.check_drug_interactions(patient_id, new_drug)
    
    if local_result.error:
        return {
            "status": "error",
            "error": local_result.error,
        }
    
    return {
        "status": "found_local" if local_result.interacting_medications else "no_interactions",
        "patient_id": patient_id,
        "new_drug": new_drug,
        "severity": local_result.severity.value,
        "interacting_medications": local_result.interacting_medications,
        "description": local_result.description,
        "recommendation": local_result.recommendation,
        "source": "Local Database (RxNav unavailable)",
        "active_medications": active_meds,
        "allergies": allergies,
        "allergy_warning": allergy_warning,
    }


def _check_allergy_match(new_drug: str, allergies: list[str]) -> str | None:
    """Check if new drug might cross-react with patient allergies."""
    new_drug_lower = new_drug.lower()
    
    for allergy in allergies:
        allergy_lower = allergy.lower()
        
        # Check for penicillin class cross-reactivity
        if "penicillin" in allergy_lower:
            if any(pen_drug in new_drug_lower for pen_drug in ["ampicillin", "amoxicillin", "penicillin"]):
                return f"WARNING: Patient is allergic to {allergy}. {new_drug} is a penicillin-class antibiotic with high cross-reactivity risk."
        
        # Check for sulfa drug cross-reactivity
        if "sulfa" in allergy_lower or "sulfon" in allergy_lower:
            if "sulfa" in new_drug_lower or "sulfon" in new_drug_lower:
                return f"WARNING: Patient is allergic to {allergy}. {new_drug} may cause cross-reaction."
        
        # Check for direct match
        if allergy_lower in new_drug_lower or new_drug_lower in allergy_lower:
            return f"CRITICAL: Patient has documented allergy to {allergy}. Do NOT prescribe {new_drug}."
    
    return None
