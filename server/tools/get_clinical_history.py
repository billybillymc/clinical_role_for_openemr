from langchain_core.tools import tool

from server.data_layer import get_ehr_provider


@tool
def get_clinical_history(patient_id: str) -> dict:
    """Retrieve the complete clinical history for a patient.

    Returns all encounters with diagnoses, vitals, and physician notes,
    along with the patient's active medication list, documented allergies,
    and medical problems (conditions/diagnoses).
    Requires a valid patient_id obtained from search_patient first.

    Args:
        patient_id: The patient's unique identifier (e.g. "PAT-001")

    Returns:
        Dict with patient demographics, allergies list, active_medications list
        (each with name, dose_mg, frequency), medical_problems list (conditions/diagnoses),
        and encounters list (each with encounter_id, date, type, diagnoses, vitals, notes).
    """
    result = get_ehr_provider().get_clinical_history(patient_id=patient_id)
    return result.model_dump()
