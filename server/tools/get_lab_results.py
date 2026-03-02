from langchain_core.tools import tool

from server.data_layer import get_ehr_provider


@tool
def get_lab_results(patient_id: str) -> dict:
    """Retrieve laboratory and test results for a patient from SOAP notes.

    Lab results in OpenEMR are documented in the Objective ("O") section of
    SOAP notes, NOT as separate observations. This tool extracts lab data
    (lipid panels, A1c, WBC, urinalysis, imaging results, spirometry, etc.)
    from the SOAP Objective sections across all encounters.

    Requires a valid patient_id obtained from search_patient first.

    Args:
        patient_id: The patient's unique identifier (e.g. "PAT-001")

    Returns:
        Dict with patient_id and a results list. Each result has test_name,
        value, unit, reference_range, date, loinc_code, and status.
    """
    result = get_ehr_provider().get_lab_results(patient_id=patient_id)
    return result.model_dump()
