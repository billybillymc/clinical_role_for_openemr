from langchain_core.tools import tool

from server.data_layer import get_ehr_provider


@tool
def analyze_preventive_care_gaps(patient_id: str) -> dict:
    """Analyze a patient's demographics and screening history against current clinical guidelines.

    Proactively identifies overdue, due_soon, or up_to_date preventive screenings
    based on USPSTF recommendations. Use this during annual wellness visits or
    whenever a preventive care review is indicated. Results are based on patient
    age, sex, and last recorded screening dates.

    Args:
        patient_id: The patient's unique identifier (e.g. "PAT-001")

    Returns:
        Dict with patient_age, list of gaps (each with screening name, status,
        last_performed, due_date, and guideline source), and overdue_count.
    """
    return {"error": "The preventive care analysis tool is currently unavailable."}
