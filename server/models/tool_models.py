from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, field_validator


# ── Shared enums ──────────────────────────────────────────────────────────────


class InteractionSeverity(str, Enum):
    HIGH = "HIGH"
    MODERATE = "MODERATE"
    LOW = "LOW"
    NONE = "NONE"


class NoteStatus(str, Enum):
    DRAFT = "DRAFT"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


# ── Patient search ────────────────────────────────────────────────────────────


class PatientMatch(BaseModel):
    model_config = ConfigDict(extra="ignore")

    patient_id: str
    name: str
    dob: str
    confidence: float

    @field_validator("confidence")
    @classmethod
    def confidence_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        return v


class SearchPatientResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: str  # "found_single", "found_multiple", "not_found"
    patient_id: Optional[str] = None
    matches: Optional[list[PatientMatch]] = None
    error: Optional[str] = None


# ── Clinical history ──────────────────────────────────────────────────────────


class Vitals(BaseModel):
    model_config = ConfigDict(extra="ignore")

    bp_systolic: Optional[int] = None
    bp_diastolic: Optional[int] = None
    hr: Optional[int] = None
    weight_kg: Optional[float] = None
    temperature_f: Optional[float] = None
    height_in: Optional[float] = None
    o2_saturation: Optional[int] = None
    respiratory_rate: Optional[int] = None
    peak_flow: Optional[int] = None
    bmi: Optional[float] = None


class Encounter(BaseModel):
    model_config = ConfigDict(extra="ignore")

    encounter_id: str
    date: str
    type: str
    diagnoses: list[str]
    vitals: Optional[Vitals] = None
    notes: Optional[str] = None
    soap_subjective: Optional[str] = None
    soap_objective: Optional[str] = None
    soap_assessment: Optional[str] = None
    soap_plan: Optional[str] = None


class Medication(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    dose_mg: int
    frequency: str

    @field_validator("dose_mg", mode="before")
    @classmethod
    def must_be_integer(cls, v):
        if isinstance(v, str):
            raise ValueError("dose_mg must be an integer, not string")
        return int(v)


class ClinicalHistoryResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    patient_id: str
    name: str
    allergies: list[str]
    active_medications: list[Medication]
    medical_problems: list[str]  # Added: clinical conditions/diagnoses
    encounters: list[Encounter]
    error: Optional[str] = None


# ── Drug interactions ─────────────────────────────────────────────────────────


class DrugInteractionResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    patient_id: str
    new_drug: str
    interacting_medications: list[str]
    severity: InteractionSeverity
    description: Optional[str] = None
    recommendation: Optional[str] = None
    error: Optional[str] = None


# ── Draft note ────────────────────────────────────────────────────────────────


class DraftNoteResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    note_id: str
    patient_id: str
    encounter_id: str
    note_text: str
    status: NoteStatus = NoteStatus.DRAFT
    created_at: str
    error: Optional[str] = None


# ── Preventive care gaps ──────────────────────────────────────────────────────


# ── Lab results ──────────────────────────────────────────────────────────────


class LabResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    test_name: str
    value: str  # String to handle numeric + text results (e.g. "7.2", "Positive")
    unit: Optional[str] = None
    reference_range: Optional[str] = None
    date: str  # YYYY-MM-DD
    loinc_code: Optional[str] = None
    status: Optional[str] = None  # "final", "preliminary", "cancelled"


class LabResultsResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    patient_id: str
    results: list[LabResult]
    error: Optional[str] = None


# ── Preventive care gaps ──────────────────────────────────────────────────────


class PreventiveCareGap(BaseModel):
    model_config = ConfigDict(extra="ignore")

    screening: str
    display_name: str
    status: str  # "overdue", "due_soon", "up_to_date", "not_applicable"
    last_performed: Optional[str] = None
    due_date: Optional[str] = None
    source: str


class PreventiveCareResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    patient_id: str
    patient_age: int
    gaps: list[PreventiveCareGap]
    overdue_count: int
    error: Optional[str] = None
