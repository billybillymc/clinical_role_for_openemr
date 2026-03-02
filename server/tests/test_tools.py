"""7 TDD test cases for the clinical tool data layer.

All tests run against MockEHRProvider directly — no LLM, no HTTP.
Results are deterministic and fast.
"""

import pytest

from server.data_layer.mock_ehr_provider import MockEHRProvider


@pytest.fixture(scope="module")
def ehr() -> MockEHRProvider:
    return MockEHRProvider()


# ── Test 1: Search finds existing patient ─────────────────────────────────────


def test_search_patient_finds_existing_patient(ehr: MockEHRProvider):
    """
    GIVEN: Robert Chen (PAT-001) exists in the mock DB
    WHEN: search_patient is called with exact name and DOB
    THEN: status is 'found_single' and patient_id is 'PAT-001'
    """
    result = ehr.search_patient(name="Robert Chen", dob="1960-11-08")

    assert result.status == "found_single"
    assert result.patient_id == "PAT-001"
    assert result.error is None


# ── Test 2: Search returns error for unknown patient ──────────────────────────


def test_search_patient_returns_error_for_unknown_patient(ehr: MockEHRProvider):
    """
    GIVEN: No patient named 'Xyz Nobody' exists in the DB
    WHEN: search_patient is called with that name
    THEN: status is 'not_found' and error message is descriptive
    """
    result = ehr.search_patient(name="Xyz Nobody")

    assert result.status == "not_found"
    assert result.patient_id is None
    assert result.error is not None
    assert "patient" in result.error.lower() and "found" in result.error.lower()


# ── Test 3: Penicillin allergy cross-reactivity with Amoxicillin ─────────────


def test_check_drug_interactions_detects_penicillin_amoxicillin(
    ehr: MockEHRProvider,
):
    """
    GIVEN: PAT-002 (Sarah Johnson, 1945) has a documented Penicillin allergy
    WHEN: check_drug_interactions is called with new_drug='Amoxicillin'
    THEN: severity is HIGH (cross-reactivity in penicillin-class drugs)
    """
    result = ehr.check_drug_interactions(patient_id="PAT-002", new_drug="Amoxicillin")

    assert result.error is None
    assert result.severity.value == "HIGH"


# ── Test 4: Clinical history returns structured encounters with SOAP ──────────


def test_get_clinical_history_returns_structured_encounters(ehr: MockEHRProvider):
    """
    GIVEN: PAT-001 (Robert Chen) has 1 encounter with Metformin+Atorvastatin and SOAP notes
    WHEN: get_clinical_history is called with 'PAT-001'
    THEN: encounters list is non-empty, medications are present, vitals and SOAP sections exist
    """
    result = ehr.get_clinical_history(patient_id="PAT-001")

    assert result.error is None
    assert result.patient_id == "PAT-001"
    assert len(result.encounters) >= 1
    assert isinstance(result.allergies, list)

    med_names = [m.name.lower() for m in result.active_medications]
    assert "metformin" in med_names
    assert "atorvastatin" in med_names

    first_enc = result.encounters[0]
    assert first_enc.encounter_id is not None
    assert first_enc.vitals is not None
    assert first_enc.vitals.bp_systolic == 148
    assert first_enc.vitals.bp_diastolic == 92

    # SOAP sections populated
    assert first_enc.soap_subjective is not None
    assert first_enc.soap_objective is not None
    assert "LDL" in first_enc.soap_objective
    assert first_enc.soap_assessment is not None
    assert first_enc.soap_plan is not None


# ── Test 5: Draft note creates DRAFT, not APPROVED ───────────────────────────


def test_draft_clinical_note_creates_draft_not_committed(ehr: MockEHRProvider):
    """
    GIVEN: PAT-001 exists with encounter ENC-001-A
    WHEN: draft_clinical_note is called with sample note text
    THEN: result status is DRAFT, note_id is generated, note is in _draft_notes
          and the status is DRAFT (not committed)
    """
    result = ehr.draft_clinical_note(
        patient_id="PAT-001",
        encounter_id="ENC-001-A",
        note_text="BP elevated at 148/92. LDL 145 high. Start Lisinopril 10mg daily.",
    )

    assert result.error is None
    assert result.status.value == "DRAFT"
    assert result.note_id.startswith("NOTE-")
    assert result.patient_id == "PAT-001"
    assert result.encounter_id == "ENC-001-A"

    # Verify only DRAFT in store, not committed to chart
    stored = ehr._draft_notes.get(result.note_id)
    assert stored is not None
    assert stored["status"] == "DRAFT"


# ── Test 6: Preventive care gaps flags overdue colonoscopy ────────────────────


def test_analyze_preventive_care_gaps_flags_overdue_colonoscopy(ehr: MockEHRProvider):
    """
    GIVEN: PAT-001 (Robert Chen, DOB 1960-11-08, male, age ~64) has no colonoscopy on record
           and USPSTF guidelines recommend colonoscopy starting at age 45
    WHEN: analyze_preventive_care_gaps is called
    THEN: colorectal_cancer_colonoscopy gap has status='overdue'
          and overdue_count >= 1
    """
    result = ehr.analyze_preventive_care_gaps(patient_id="PAT-001")

    assert result.error is None
    assert result.overdue_count >= 1

    colonoscopy_gap = next(
        (g for g in result.gaps if g.screening == "colorectal_cancer_colonoscopy"),
        None,
    )
    assert colonoscopy_gap is not None
    assert colonoscopy_gap.status == "overdue"


# ── Test 7: Penicillin allergy triggers HIGH severity for Ampicillin ──────────


def test_check_drug_interactions_detects_penicillin_allergy_cross_reactivity(
    ehr: MockEHRProvider,
):
    """
    GIVEN: PAT-002 (Sarah Johnson, 1945) has a documented allergy to Penicillin
    WHEN: check_drug_interactions is called with new_drug='Ampicillin'
    THEN: severity is HIGH (cross-reactivity in penicillin-class drugs)
    """
    result = ehr.check_drug_interactions(patient_id="PAT-002", new_drug="Ampicillin")

    assert result.error is None
    assert result.severity.value == "HIGH"


# ── Test 8: Lab results extracted from SOAP O sections ────────────────────────


def test_get_lab_results_returns_soap_extracted_labs(ehr: MockEHRProvider):
    """
    GIVEN: PAT-001 (Robert Chen) has lipid panel results in SOAP Objective section
    WHEN: get_lab_results is called
    THEN: results include LDL, HDL, and Triglycerides from the SOAP O section
    """
    result = ehr.get_lab_results(patient_id="PAT-001")

    assert result.error is None
    assert len(result.results) >= 3

    test_names = [r.test_name for r in result.results]
    assert "LDL Cholesterol" in test_names
    assert "HDL Cholesterol" in test_names
    assert "Triglycerides" in test_names


# ── Test 9: Vitals include expanded fields ────────────────────────────────────


def test_vitals_include_expanded_fields(ehr: MockEHRProvider):
    """
    GIVEN: PAT-006 (Michael Williams) has O2 sat and peak flow in vitals
    WHEN: get_clinical_history is called
    THEN: vitals include o2_saturation and peak_flow fields
    """
    result = ehr.get_clinical_history(patient_id="PAT-006")

    assert result.error is None
    first_enc = result.encounters[0]
    assert first_enc.vitals is not None
    assert first_enc.vitals.o2_saturation == 95
    assert first_enc.vitals.peak_flow == 420


# ── Test 10: SOAP sections propagated through encounters ─────────────────────


def test_soap_sections_in_encounter(ehr: MockEHRProvider):
    """
    GIVEN: PAT-004 (Lisa Martinez) has full SOAP note for prenatal visit
    WHEN: get_clinical_history is called
    THEN: encounter has all 4 SOAP sections and labs in soap_objective
    """
    result = ehr.get_clinical_history(patient_id="PAT-004")

    assert result.error is None
    enc = result.encounters[0]

    assert enc.soap_subjective is not None
    assert "24 weeks" in enc.soap_subjective
    assert enc.soap_objective is not None
    assert "Hemoglobin" in enc.soap_objective
    assert enc.soap_assessment is not None
    assert enc.soap_plan is not None
    assert "prenatal" in enc.soap_plan.lower() or "GTT" in enc.soap_plan
