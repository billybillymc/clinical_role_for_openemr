from langchain_core.tools import tool

from server.data_layer import get_ehr_provider


@tool
def draft_clinical_note(patient_id: str, encounter_id: str, note_text: str) -> dict:
    """Stage a clinical note as a DRAFT associated with a specific patient encounter.

    IMPORTANT: This note is NEVER automatically committed to the patient record.
    It is flagged as DRAFT and requires explicit physician review and approval
    via the human-in-the-loop (HITL) approval workflow. A note_id is returned
    which the provider uses to review, edit, and approve the note.

    Args:
        patient_id: The patient's unique identifier (e.g. "PAT-001")
        encounter_id: The specific encounter ID this note belongs to (e.g. "ENC-001-A")
        note_text: The full SOAP note text to stage as a draft

    Returns:
        Dict with note_id, patient_id, encounter_id, note_text, status (always DRAFT),
        and created_at timestamp.
    """
    result = get_ehr_provider().draft_clinical_note(
        patient_id=patient_id,
        encounter_id=encounter_id,
        note_text=note_text,
    )
    return result.model_dump()
