from langchain_core.tools import tool

from server.agent.input_validator import sanitize_patient_name
from server.data_layer import get_ehr_provider


@tool
def search_patient(name: str, dob: str = "") -> dict:
    """Search the patient database by name and optional date of birth (YYYY-MM-DD format).

    Returns a patient_id for a definitive single match, or a list of candidate patients
    when multiple patients share the same name. Always call this tool first to resolve
    a patient before calling any other clinical tools.

    IMPORTANT: If status is 'found_multiple', you MUST display ALL matching patients
    to the provider with their names and dates of birth so they can choose the correct
    one. Never just ask for a DOB without showing the available options.

    Args:
        name: Patient's full name (e.g. "Lisa Martinez")
        dob: Optional date of birth in YYYY-MM-DD format (e.g. "1968-03-15")

    Returns:
        Dict with status ('found_single', 'found_multiple', or 'not_found'),
        patient_id (if single match), matches list (with name, dob, patient_id for each),
        and optional error message.
    """
    result = get_ehr_provider().search_patient(name=sanitize_patient_name(name), dob=dob or None)
    return result.model_dump()
