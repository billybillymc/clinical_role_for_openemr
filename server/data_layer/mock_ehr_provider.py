from __future__ import annotations

import uuid
from datetime import date, datetime
from difflib import SequenceMatcher
from typing import Optional

from server.data_layer.base_ehr_provider import BaseEHRProvider
from server.models.tool_models import (
    ClinicalHistoryResult,
    DraftNoteResult,
    DrugInteractionResult,
    Encounter,
    InteractionSeverity,
    LabResult,
    LabResultsResult,
    Medication,
    NoteStatus,
    PatientMatch,
    PreventiveCareGap,
    PreventiveCareResult,
    SearchPatientResult,
    Vitals,
)

# Mapping of screening key to patient record field
_SCREENING_TO_FIELD: dict[str, str] = {
    "colorectal_cancer_colonoscopy": "last_colonoscopy",
    "breast_cancer_mammogram": "last_mammogram",
}

_SEVERITY_RANK: dict[str, int] = {"HIGH": 3, "MODERATE": 2, "LOW": 1, "NONE": 0}

# Hardcoded test data matching the 6 patients in OpenEMR.
# Vitals are stored in OpenEMR's vitals section; lab results live in SOAP "O".
_MOCK_PATIENTS = [
    {
        "patient_id": "PAT-001",
        "name": "Robert Chen",
        "dob": "1960-11-08",
        "sex": "male",
        "allergies": ["Codeine", "Latex"],
        "active_medications": [
            {"name": "Metformin", "dose_mg": 1000, "frequency": "twice daily"},
            {"name": "Glipizide", "dose_mg": 5, "frequency": "daily"},
            {"name": "Amlodipine", "dose_mg": 5, "frequency": "daily"},
            {"name": "Atorvastatin", "dose_mg": 40, "frequency": "daily"},
        ],
        "medical_problems": ["Type 2 Diabetes Mellitus", "Hypertension", "Hyperlipidemia"],
        "encounters": [
            {
                "encounter_id": "ENC-001-A",
                "date": "2024-06-10",
                "type": "Office Visit",
                "diagnoses": ["Essential hypertension, Stage 2", "Mixed hyperlipidemia"],
                "vitals": {
                    "bp_systolic": 148,
                    "bp_diastolic": 92,
                    "hr": 76,
                    "weight_kg": 88.5,
                    "height_in": 71,
                },
                "soap_subjective": "Patient reports occasional headaches and 'salty' diet. Denies chest pain.",
                "soap_objective": "BP elevated on two readings. Heart rate regular. No peripheral edema. Labs/Results: Lipid Panel: LDL 145 (High), HDL 38 (Low), Triglycerides 210.",
                "soap_assessment": "Essential hypertension, Stage 2; Mixed hyperlipidemia.",
                "soap_plan": "Start Lisinopril 10mg daily. Low-sodium diet education provided.",
            },
        ],
    },
    {
        "patient_id": "PAT-002",
        "name": "Sarah Johnson",
        "dob": "1945-01-08",
        "sex": "female",
        "allergies": ["Penicillin"],
        "active_medications": [],
        "medical_problems": ["Acute maxillary sinusitis"],
        "encounters": [
            {
                "encounter_id": "ENC-002-A",
                "date": "2024-06-12",
                "type": "Office Visit",
                "diagnoses": ["Acute maxillary sinusitis, presumed bacterial"],
                "vitals": {
                    "bp_systolic": 122,
                    "bp_diastolic": 78,
                    "temperature_f": 100.1,
                    "weight_kg": 63.5,
                    "height_in": 65,
                },
                "soap_subjective": "Facial pain for 10 days. Yellow-green nasal discharge. Worsening cough at night.",
                "soap_objective": "Tenderness over maxillary sinuses. Congested turbinates. Labs/Results: Rapid Flu/COVID: Negative. WBC: 11.5 (Slightly elevated).",
                "soap_assessment": "Acute maxillary sinusitis, presumed bacterial.",
                "soap_plan": "Amoxicillin-Potassium Clavulanate 875-125mg BID x 7 days.",
            },
        ],
    },
    {
        "patient_id": "PAT-003",
        "name": "Sarah Johnson",
        "dob": "1992-03-12",
        "sex": "female",
        "allergies": [],
        "active_medications": [
            {"name": "Albuterol", "dose_mg": 90, "frequency": "as needed"},
            {"name": "Fluticasone", "dose_mg": 110, "frequency": "twice daily"},
        ],
        "medical_problems": [],
        "encounters": [
            {
                "encounter_id": "ENC-003-A",
                "date": "2024-06-15",
                "type": "Annual Wellness Visit",
                "diagnoses": ["General adult medical examination without abnormal findings"],
                "vitals": {
                    "bp_systolic": 118,
                    "bp_diastolic": 74,
                    "temperature_f": 98.4,
                    "weight_kg": 70.3,
                    "height_in": 64,
                },
                "soap_subjective": "Presenting for annual physical. Feeling well. Walking 30 mins daily.",
                "soap_objective": "Alert/Oriented x3. Heart sounds regular. Lungs clear. Skin check normal. Labs/Results: HbA1c: 5.6% (Normal). TSH: 2.1 mIU/L (Normal).",
                "soap_assessment": "Encounter for general adult medical examination without abnormal findings.",
                "soap_plan": "Schedule screening colonoscopy (age-appropriate). Continue daily multivitamin.",
            },
        ],
    },
    {
        "patient_id": "PAT-004",
        "name": "Lisa Martinez",
        "dob": "1998-09-20",
        "sex": "female",
        "allergies": ["Erythromycin"],
        "active_medications": [
            {"name": "Prenatal vitamins", "dose_mg": 0, "frequency": "daily"},
            {"name": "Levothyroxine", "dose_mg": 50, "frequency": "daily"},
            {"name": "Insulin", "dose_mg": 0, "frequency": "as directed"},
            {"name": "Labetalol", "dose_mg": 200, "frequency": "twice daily"},
        ],
        "medical_problems": ["Gestational diabetes", "Pregnancy (24 weeks)", "Hypothyroidism"],
        "encounters": [
            {
                "encounter_id": "ENC-004-A",
                "date": "2024-06-18",
                "type": "Prenatal Visit",
                "diagnoses": ["Supervision of normal pregnancy, second trimester"],
                "vitals": {
                    "bp_systolic": 115,
                    "bp_diastolic": 72,
                    "weight_kg": 73.5,
                },
                "soap_subjective": "24 weeks gestation. Reports increased fetal movement. Mild lower back pain.",
                "soap_objective": "Fundal height 24cm. Mild dependent edema in ankles (+1). Fetal Heart Tone: 145 bpm. Labs/Results: Urinalysis: Glucose negative, Protein negative. Hemoglobin: 11.2 g/dL.",
                "soap_assessment": "Supervision of normal pregnancy, second trimester.",
                "soap_plan": "Continue prenatal vitamins. Schedule Glucose Tolerance Test (GTT).",
            },
        ],
    },
    {
        "patient_id": "PAT-005",
        "name": "Thomas Reyes",
        "dob": "1988-05-14",
        "sex": "male",
        "allergies": [],
        "active_medications": [],
        "medical_problems": ["Sprain of lateral ligament of right ankle, Grade II"],
        "encounters": [
            {
                "encounter_id": "ENC-005-A",
                "date": "2024-06-20",
                "type": "Urgent Care",
                "diagnoses": ["Sprain of lateral ligament of right ankle, Grade II"],
                "vitals": {
                    "bp_systolic": 130,
                    "bp_diastolic": 84,
                    "hr": 90,
                    "weight_kg": 81.6,
                    "height_in": 69,
                },
                "soap_subjective": "Inverted right ankle playing basketball. Immediate swelling and 'pop' heard.",
                "soap_objective": "Edema over lateral malleolus. Positive anterior drawer test. Labs/Results: X-Ray Right Ankle: No fracture identified. Soft tissue swelling noted.",
                "soap_assessment": "Sprain of lateral ligament of right ankle, Grade II.",
                "soap_plan": "RICE protocol (Rest, Ice, Compression, Elevation). Ibuprofen 400mg.",
            },
        ],
    },
    {
        "patient_id": "PAT-006",
        "name": "Michael Williams",
        "dob": "1956-02-28",
        "sex": "male",
        "allergies": [],
        "active_medications": [
            {"name": "Albuterol", "dose_mg": 90, "frequency": "as needed"},
            {"name": "Fluticasone/Salmeterol", "dose_mg": 250, "frequency": "twice daily"},
        ],
        "medical_problems": ["Moderate persistent asthma"],
        "encounters": [
            {
                "encounter_id": "ENC-006-A",
                "date": "2024-06-22",
                "type": "Follow-up Visit",
                "diagnoses": ["Moderate persistent asthma, exacerbated by seasonal allergies"],
                "vitals": {
                    "o2_saturation": 95,
                    "weight_kg": 97.5,
                    "peak_flow": 420,
                },
                "soap_subjective": "Increased wheezing at night. Using Albuterol rescue inhaler 5x per week.",
                "soap_objective": "End-expiratory wheezing noted in bilateral lower lobes. Labs/Results: Spirometry: FEV1/FVC ratio slightly reduced at 68%.",
                "soap_assessment": "Moderate persistent asthma, exacerbated by seasonal allergies.",
                "soap_plan": "Increase Fluticasone/Salmeterol to 2 puffs BID. Continue Albuterol PRN.",
            },
        ],
    },
]

_DRUG_INTERACTIONS = {
    "aspirin|warfarin": {
        "severity": "HIGH",
        "description": "Increased bleeding risk when combining anticoagulants",
        "recommendation": "Consider alternative antiplatelet or monitor INR closely",
    },
    "amoxicillin|penicillin": {
        "severity": "HIGH",
        "description": "Cross-reactivity in penicillin-class antibiotics",
        "recommendation": "DO NOT PRESCRIBE. Use alternative antibiotic class.",
    },
    "ampicillin|penicillin": {
        "severity": "HIGH",
        "description": "Cross-reactivity in penicillin-class antibiotics",
        "recommendation": "DO NOT PRESCRIBE. Use alternative antibiotic class.",
    },
}

# Lab results extracted from SOAP "O" sections — mirrors what OpenEMR stores
_MOCK_LAB_RESULTS: dict[str, list[dict]] = {
    "PAT-001": [  # Robert Chen
        {"test_name": "LDL Cholesterol", "value": "145 (High)", "unit": "mg/dL", "reference_range": "<100 mg/dL", "date": "2024-06-10", "loinc_code": None, "status": "final"},
        {"test_name": "HDL Cholesterol", "value": "38 (Low)", "unit": "mg/dL", "reference_range": ">40 mg/dL", "date": "2024-06-10", "loinc_code": None, "status": "final"},
        {"test_name": "Triglycerides", "value": "210", "unit": "mg/dL", "reference_range": "<150 mg/dL", "date": "2024-06-10", "loinc_code": None, "status": "final"},
    ],
    "PAT-002": [  # Sarah Johnson (Sinusitis)
        {"test_name": "Rapid Flu/COVID", "value": "Negative", "unit": None, "reference_range": None, "date": "2024-06-12", "loinc_code": None, "status": "final"},
        {"test_name": "WBC", "value": "11.5 (Slightly elevated)", "unit": "x10^3/uL", "reference_range": "4.5-11.0 x10^3/uL", "date": "2024-06-12", "loinc_code": None, "status": "final"},
    ],
    "PAT-003": [  # Sarah Johnson (Annual)
        {"test_name": "HbA1c", "value": "5.6 (Normal)", "unit": "%", "reference_range": "4.0-5.6 %", "date": "2024-06-15", "loinc_code": None, "status": "final"},
        {"test_name": "TSH", "value": "2.1 (Normal)", "unit": "mIU/L", "reference_range": "0.4-4.0 mIU/L", "date": "2024-06-15", "loinc_code": None, "status": "final"},
    ],
    "PAT-004": [  # Lisa Martinez
        {"test_name": "Glucose (Urine)", "value": "negative", "unit": None, "reference_range": None, "date": "2024-06-18", "loinc_code": None, "status": "final"},
        {"test_name": "Protein (Urine)", "value": "negative", "unit": None, "reference_range": None, "date": "2024-06-18", "loinc_code": None, "status": "final"},
        {"test_name": "Hemoglobin", "value": "11.2", "unit": "g/dL", "reference_range": "12.0-16.0 g/dL", "date": "2024-06-18", "loinc_code": None, "status": "final"},
    ],
    "PAT-005": [  # Thomas Reyes
        {"test_name": "X-Ray", "value": "No fracture identified. Soft tissue swelling noted", "unit": None, "reference_range": None, "date": "2024-06-20", "loinc_code": None, "status": "final"},
    ],
    "PAT-006": [  # Michael Williams
        {"test_name": "FEV1/FVC Ratio", "value": "68", "unit": "%", "reference_range": ">70 %", "date": "2024-06-22", "loinc_code": None, "status": "final"},
    ],
}

_CLINICAL_GUIDELINES = [
    {
        "screening": "colorectal_cancer_colonoscopy",
        "display_name": "Colorectal Cancer Screening (Colonoscopy)",
        "applies_to_sex": ["male", "female"],
        "start_age": 45,
        "end_age": 75,
        "interval_years": 10,
        "source": "USPSTF 2021",
    },
    {
        "screening": "breast_cancer_mammogram",
        "display_name": "Breast Cancer Screening (Mammogram)",
        "applies_to_sex": ["female"],
        "start_age": 50,
        "end_age": 74,
        "interval_years": 2,
        "source": "USPSTF 2016",
    },
]


class MockEHRProvider(BaseEHRProvider):
    """Concrete EHR provider backed by hardcoded test data.

    Implements the MockEHRProvider pattern for testing with synthetic clinical
    data that doesn't require a live OpenEMR instance or JSON files.
    """

    def __init__(self) -> None:
        self._patients: list[dict] = _MOCK_PATIENTS
        self._interactions: dict[str, dict] = _DRUG_INTERACTIONS
        self._guidelines: list[dict] = _CLINICAL_GUIDELINES
        self._draft_notes: dict[str, dict] = {}

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _name_similarity(a: str, b: str) -> float:
        return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()

    def _find_patient(self, patient_id: str) -> Optional[dict]:
        return next((p for p in self._patients if p["patient_id"] == patient_id), None)

    # ── Tool implementations ──────────────────────────────────────────────────

    def search_patient(self, name: str, dob: Optional[str] = None) -> SearchPatientResult:
        try:
            matches: list[PatientMatch] = []
            for p in self._patients:
                sim = self._name_similarity(name, p["name"])
                if sim >= 0.7:
                    # Exact name + DOB match → definitive single result
                    if dob and p["dob"] == dob:
                        return SearchPatientResult(
                            status="found_single",
                            patient_id=p["patient_id"],
                            matches=[
                                PatientMatch(
                                    patient_id=p["patient_id"],
                                    name=p["name"],
                                    dob=p["dob"],
                                    confidence=1.0,
                                )
                            ],
                        )
                    matches.append(
                        PatientMatch(
                            patient_id=p["patient_id"],
                            name=p["name"],
                            dob=p["dob"],
                            confidence=round(sim, 2),
                        )
                    )

            if not matches:
                return SearchPatientResult(
                    status="not_found",
                    error=f"No patient found matching name '{name}'. Verify spelling or provide DOB.",
                )
            if len(matches) == 1:
                return SearchPatientResult(
                    status="found_single",
                    patient_id=matches[0].patient_id,
                    matches=matches,
                )
            return SearchPatientResult(status="found_multiple", matches=matches)

        except Exception as e:
            return SearchPatientResult(status="not_found", error=str(e))

    def get_clinical_history(self, patient_id: str) -> ClinicalHistoryResult:
        try:
            patient = self._find_patient(patient_id)
            if not patient:
                return ClinicalHistoryResult(
                    patient_id=patient_id,
                    name="",
                    allergies=[],
                    active_medications=[],
                    medical_problems=[],
                    encounters=[],
                    error=f"Patient ID '{patient_id}' not found.",
                )

            encounters = []
            for e in patient.get("encounters", []):
                soap_s = e.get("soap_subjective")
                soap_o = e.get("soap_objective")
                soap_a = e.get("soap_assessment")
                soap_p = e.get("soap_plan")
                # Build combined notes from SOAP sections if not explicitly set
                notes = e.get("notes")
                if not notes and any([soap_s, soap_o, soap_a, soap_p]):
                    parts = []
                    if soap_s:
                        parts.append(f"S: {soap_s}")
                    if soap_o:
                        parts.append(f"O: {soap_o}")
                    if soap_a:
                        parts.append(f"A: {soap_a}")
                    if soap_p:
                        parts.append(f"P: {soap_p}")
                    notes = "\n".join(parts)
                encounters.append(
                    Encounter(
                        encounter_id=e["encounter_id"],
                        date=e["date"],
                        type=e["type"],
                        diagnoses=e["diagnoses"],
                        vitals=Vitals(**e["vitals"]) if e.get("vitals") else None,
                        notes=notes,
                        soap_subjective=soap_s,
                        soap_objective=soap_o,
                        soap_assessment=soap_a,
                        soap_plan=soap_p,
                    )
                )
            meds = [Medication(**m) for m in patient.get("active_medications", [])]

            return ClinicalHistoryResult(
                patient_id=patient_id,
                name=patient["name"],
                allergies=patient.get("allergies", []),
                active_medications=meds,
                medical_problems=patient.get("medical_problems", []),
                encounters=encounters,
            )

        except Exception as e:
            return ClinicalHistoryResult(
                patient_id=patient_id,
                name="",
                allergies=[],
                active_medications=[],
                medical_problems=[],
                encounters=[],
                error=str(e),
            )

    def check_drug_interactions(
        self, patient_id: str, new_drug: str
    ) -> DrugInteractionResult:
        try:
            patient = self._find_patient(patient_id)
            if not patient:
                return DrugInteractionResult(
                    patient_id=patient_id,
                    new_drug=new_drug,
                    interacting_medications=[],
                    severity=InteractionSeverity.NONE,
                    error=f"Patient ID '{patient_id}' not found.",
                )

            new_drug_lower = new_drug.lower().strip()
            active_med_names = [
                m["name"].lower() for m in patient.get("active_medications", [])
            ]
            allergy_names = [a.lower() for a in patient.get("allergies", [])]

            worst_severity = InteractionSeverity.NONE
            interacting: list[str] = []
            worst_description: Optional[str] = None
            worst_recommendation: Optional[str] = None

            # Check active medications
            for med_name in active_med_names:
                key = "|".join(sorted([new_drug_lower, med_name]))
                if key in self._interactions:
                    interaction = self._interactions[key]
                    interacting.append(med_name.capitalize())
                    sev = InteractionSeverity(interaction["severity"])
                    if _SEVERITY_RANK[sev] > _SEVERITY_RANK[worst_severity]:
                        worst_severity = sev
                        worst_description = interaction["description"]
                        worst_recommendation = interaction["recommendation"]

            # Check allergies (cross-reactivity)
            for allergy in allergy_names:
                key = "|".join(sorted([new_drug_lower, allergy]))
                if key in self._interactions:
                    interaction = self._interactions[key]
                    interacting.append(f"{allergy.capitalize()} (ALLERGY)")
                    if _SEVERITY_RANK["HIGH"] > _SEVERITY_RANK[worst_severity]:
                        worst_severity = InteractionSeverity.HIGH
                        worst_description = interaction["description"]
                        worst_recommendation = interaction["recommendation"]

            return DrugInteractionResult(
                patient_id=patient_id,
                new_drug=new_drug,
                interacting_medications=interacting,
                severity=worst_severity,
                description=worst_description,
                recommendation=worst_recommendation,
            )

        except Exception as e:
            return DrugInteractionResult(
                patient_id=patient_id,
                new_drug=new_drug,
                interacting_medications=[],
                severity=InteractionSeverity.NONE,
                error=str(e),
            )

    def draft_clinical_note(
        self, patient_id: str, encounter_id: str, note_text: str
    ) -> DraftNoteResult:
        try:
            patient = self._find_patient(patient_id)
            if not patient:
                return DraftNoteResult(
                    note_id="",
                    patient_id=patient_id,
                    encounter_id=encounter_id,
                    note_text="",
                    created_at="",
                    error=f"Patient ID '{patient_id}' not found.",
                )

            note_id = f"NOTE-{uuid.uuid4().hex[:8].upper()}"
            note: dict = {
                "note_id": note_id,
                "patient_id": patient_id,
                "encounter_id": encounter_id,
                "note_text": note_text,
                "status": NoteStatus.DRAFT,
                "created_at": datetime.utcnow().isoformat(),
            }
            self._draft_notes[note_id] = note
            return DraftNoteResult(**note)

        except Exception as e:
            return DraftNoteResult(
                note_id="",
                patient_id=patient_id,
                encounter_id=encounter_id,
                note_text="",
                created_at="",
                error=str(e),
            )

    def approve_note(self, note_id: str, approved_text: str) -> DraftNoteResult:
        """Called by the HITL approval endpoint. Not exposed as an agent tool."""
        if note_id not in self._draft_notes:
            return DraftNoteResult(
                note_id=note_id,
                patient_id="",
                encounter_id="",
                note_text="",
                created_at="",
                error=f"Draft note '{note_id}' not found.",
            )
        note = self._draft_notes[note_id]
        note["note_text"] = approved_text
        note["status"] = NoteStatus.APPROVED
        return DraftNoteResult(**note)

    def get_lab_results(self, patient_id: str) -> LabResultsResult:
        try:
            patient = self._find_patient(patient_id)
            if not patient:
                return LabResultsResult(
                    patient_id=patient_id,
                    results=[],
                    error=f"Patient ID '{patient_id}' not found.",
                )

            raw = _MOCK_LAB_RESULTS.get(patient_id, [])
            results = [LabResult(**r) for r in raw]
            return LabResultsResult(patient_id=patient_id, results=results)

        except Exception as e:
            return LabResultsResult(
                patient_id=patient_id, results=[], error=str(e)
            )

    def analyze_preventive_care_gaps(self, patient_id: str) -> PreventiveCareResult:
        try:
            patient = self._find_patient(patient_id)
            if not patient:
                return PreventiveCareResult(
                    patient_id=patient_id,
                    patient_age=0,
                    gaps=[],
                    overdue_count=0,
                    error=f"Patient ID '{patient_id}' not found.",
                )

            dob = date.fromisoformat(patient["dob"])
            today = date.today()
            age = (today - dob).days // 365
            sex = patient["sex"]
            gaps: list[PreventiveCareGap] = []

            for guideline in self._guidelines:
                if sex not in guideline["applies_to_sex"]:
                    gaps.append(
                        PreventiveCareGap(
                            screening=guideline["screening"],
                            display_name=guideline["display_name"],
                            status="not_applicable",
                            source=guideline["source"],
                        )
                    )
                    continue

                if not (guideline["start_age"] <= age <= guideline["end_age"]):
                    gaps.append(
                        PreventiveCareGap(
                            screening=guideline["screening"],
                            display_name=guideline["display_name"],
                            status="not_applicable",
                            source=guideline["source"],
                        )
                    )
                    continue

                last_field = _SCREENING_TO_FIELD.get(guideline["screening"])
                last_date_str: Optional[str] = (
                    patient.get(last_field) if last_field else None
                )
                interval = guideline["interval_years"]

                if last_date_str is None:
                    status = "overdue"
                    due_date = None
                else:
                    last_date = date.fromisoformat(last_date_str)
                    due = date(
                        last_date.year + interval, last_date.month, last_date.day
                    )
                    if today > due:
                        status = "overdue"
                    elif (due - today).days <= 180:
                        status = "due_soon"
                    else:
                        status = "up_to_date"
                    due_date = due.isoformat()

                gaps.append(
                    PreventiveCareGap(
                        screening=guideline["screening"],
                        display_name=guideline["display_name"],
                        status=status,
                        last_performed=last_date_str,
                        due_date=due_date,
                        source=guideline["source"],
                    )
                )

            overdue_count = sum(1 for g in gaps if g.status == "overdue")
            return PreventiveCareResult(
                patient_id=patient_id,
                patient_age=age,
                gaps=gaps,
                overdue_count=overdue_count,
            )

        except Exception as e:
            return PreventiveCareResult(
                patient_id=patient_id,
                patient_age=0,
                gaps=[],
                overdue_count=0,
                error=str(e),
            )
