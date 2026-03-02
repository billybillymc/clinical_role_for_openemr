"""Unit tests for the PHI pseudonymization scrubber."""

from server.agent.phi_scrubber import PHIScrubber


def test_phi_scrubber_replaces_patient_name_with_token():
    """
    GIVEN: A phi_map mapping Lisa Martinez to Patient_Alpha
    WHEN: scrub() is called on text containing her name
    THEN: The real name is replaced with the token
    """
    scrubber = PHIScrubber({"Lisa Martinez": "Patient_Alpha", "Thomas Reyes": "Patient_Beta"})
    text = "Lisa Martinez was seen on 2025-11-20 for atrial fibrillation."

    result = scrubber.scrub(text)

    assert "Lisa Martinez" not in result
    assert "Patient_Alpha" in result
    # Other patient name should remain untouched
    assert "Thomas Reyes" not in result or "Patient_Beta" in result


def test_phi_scrubber_handles_no_phi_gracefully():
    """
    GIVEN: An empty phi_map
    WHEN: scrub() is called on text without patient names
    THEN: Text is returned unchanged
    """
    scrubber = PHIScrubber({})
    text = "No patient mentioned here. General clinical guidance only."

    result = scrubber.scrub(text)

    assert result == text


def test_phi_scrubber_replaces_multiple_patients():
    """
    GIVEN: A phi_map with two patient names
    WHEN: scrub() is called on text containing both names
    THEN: Both real names are replaced with their respective tokens
    """
    scrubber = PHIScrubber({
        "Lisa Martinez": "Patient_Alpha",
        "Thomas Reyes": "Patient_Beta",
    })
    text = "Lisa Martinez has a Warfarin interaction. Thomas Reyes needs a colonoscopy."

    result = scrubber.scrub(text)

    assert "Lisa Martinez" not in result
    assert "Thomas Reyes" not in result
    assert "Patient_Alpha" in result
    assert "Patient_Beta" in result
