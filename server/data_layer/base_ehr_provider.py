from abc import ABC, abstractmethod
from typing import Optional

from server.models.tool_models import (
    ClinicalHistoryResult,
    DraftNoteResult,
    DrugInteractionResult,
    LabResultsResult,
    PreventiveCareResult,
    SearchPatientResult,
)


class BaseEHRProvider(ABC):
    """Abstract base class for EHR provider integrations.

    This ABC decouples agent reasoning from any specific EHR implementation,
    enabling portability across OpenEMR, Epic, Cerner, or mock data.
    """

    @abstractmethod
    def search_patient(self, name: str, dob: Optional[str] = None) -> SearchPatientResult:
        """Resolve a patient by name/DOB to a patient_id."""
        ...

    @abstractmethod
    def get_clinical_history(self, patient_id: str) -> ClinicalHistoryResult:
        """Return full clinical history for a patient_id."""
        ...

    @abstractmethod
    def check_drug_interactions(
        self, patient_id: str, new_drug: str
    ) -> DrugInteractionResult:
        """Cross-reference new_drug against patient active meds and allergies."""
        ...

    @abstractmethod
    def draft_clinical_note(
        self, patient_id: str, encounter_id: str, note_text: str
    ) -> DraftNoteResult:
        """Stage a clinical note as DRAFT. Never auto-commits."""
        ...

    @abstractmethod
    def get_lab_results(self, patient_id: str) -> LabResultsResult:
        """Return laboratory observation results for a patient."""
        ...

    @abstractmethod
    def analyze_preventive_care_gaps(self, patient_id: str) -> PreventiveCareResult:
        """Compare patient demographics against clinical guidelines."""
        ...
