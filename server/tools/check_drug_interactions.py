from langchain_core.tools import tool

from server.data_layer import get_ehr_provider


@tool
def check_drug_interactions(patient_id: str, new_drug: str) -> dict:
    """Check whether a new drug interacts with a patient's current medications or known allergies.

    This is a STRICT verification tool that cross-references against a curated
    drug interaction database. Always call this before suggesting or prescribing
    a new medication. The severity scale is HIGH (avoid), MODERATE (use with caution),
    LOW (monitor), or NONE (no known interaction).

    Args:
        patient_id: The patient's unique identifier (e.g. "PAT-001")
        new_drug: Name of the drug to check (e.g. "Aspirin", "Clarithromycin")

    Returns:
        Dict with severity (HIGH/MODERATE/LOW/NONE), list of interacting_medications,
        clinical description of the interaction, and a recommendation.
    """
    result = get_ehr_provider().check_drug_interactions(patient_id=patient_id, new_drug=new_drug)
    return result.model_dump()
