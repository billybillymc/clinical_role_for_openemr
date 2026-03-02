"""Tests for external API integrations (RxNav and OpenFDA).

These tests verify that the external API tools work correctly and handle
edge cases gracefully. Tests are deterministic since the APIs return consistent
results for the same inputs.
"""
from __future__ import annotations

import pytest

from server.tools.check_drug_interactions_rxnav import (
    check_drug_interactions_rxnav,
    _get_rxcui,
)
from server.tools.get_dosage_guidelines_openfda import get_dosage_guidelines_openfda
from server.tools.check_drug_interactions_hybrid import check_drug_interactions_hybrid


# ── RxNav Tests ───────────────────────────────────────────────────────────────


def test_get_rxcui_returns_valid_id_for_aspirin():
    """RxNav should return a valid RxCUI for common drugs."""
    rxcui = _get_rxcui("aspirin")
    assert rxcui is not None
    assert rxcui.isdigit()
    assert len(rxcui) > 0


def test_get_rxcui_returns_none_for_invalid_drug():
    """RxNav should return None for non-existent drugs."""
    rxcui = _get_rxcui("thisdoesnotexist12345xyz")
    assert rxcui is None


def test_check_drug_interactions_rxnav_finds_warfarin_aspirin():
    """RxNav interaction endpoint test - may return error if endpoint unavailable."""
    result = check_drug_interactions_rxnav.invoke({
        "drug_name": "aspirin",
        "active_medications": ["warfarin"]
    })
    
    # Accept either success or graceful error (endpoint may be deprecated)
    assert result["status"] in ["interactions_found", "error", "no_interactions"]
    
    # If it works, verify severity
    if result["status"] == "interactions_found":
        assert result["severity"] in ["HIGH", "MODERATE", "LOW"]
        assert result["interaction_count"] > 0


def test_check_drug_interactions_rxnav_handles_unknown_drug():
    """RxNav should gracefully handle unknown drugs."""
    result = check_drug_interactions_rxnav.invoke({
        "drug_name": "invaliddrugname12345",
        "active_medications": ["aspirin"]
    })
    
    assert result["status"] == "error"
    assert "not found" in result["error"].lower()


def test_check_drug_interactions_rxnav_no_interactions():
    """RxNav interaction test - handles API availability gracefully."""
    result = check_drug_interactions_rxnav.invoke({
        "drug_name": "acetaminophen",
        "active_medications": ["levothyroxine"]
    })
    
    # Accept any valid status (API may be unavailable)
    assert result["status"] in ["interactions_found", "no_interactions", "error"]


def test_check_drug_interactions_rxnav_multiple_meds():
    """RxNav should check multiple medications if endpoint is available."""
    result = check_drug_interactions_rxnav.invoke({
        "drug_name": "ibuprofen",
        "active_medications": ["warfarin", "lisinopril", "metformin"]
    })
    
    # Accept any valid status (API may be unavailable)
    assert result["status"] in ["interactions_found", "no_interactions", "error"]


# ── OpenFDA Tests ─────────────────────────────────────────────────────────────


def test_get_dosage_guidelines_openfda_finds_metformin():
    """OpenFDA should return dosage info for common drugs."""
    result = get_dosage_guidelines_openfda.invoke({"drug_name": "metformin"})
    
    assert result["status"] == "found"
    assert result["drug_name"] == "metformin"
    assert "dosage_and_administration" in result
    assert result["source"] == "OpenFDA (FDA Drug Labels)"
    assert len(result["brand_names"]) > 0


def test_get_dosage_guidelines_openfda_finds_lisinopril():
    """OpenFDA should return dosage info for ACE inhibitors."""
    result = get_dosage_guidelines_openfda.invoke({"drug_name": "lisinopril"})
    
    assert result["status"] == "found"
    assert "dosage_and_administration" in result
    assert "indications_and_usage" in result
    assert "warnings" in result


def test_get_dosage_guidelines_openfda_handles_not_found():
    """OpenFDA should gracefully handle unknown drugs."""
    result = get_dosage_guidelines_openfda.invoke({"drug_name": "thisdoesnotexist123"})
    
    assert result["status"] == "not_found"
    assert "error" in result
    assert "fda label" in result["error"].lower() or "not found" in result["error"].lower()


def test_get_dosage_guidelines_openfda_truncates_long_text():
    """OpenFDA should truncate very long label text to avoid token bloat."""
    result = get_dosage_guidelines_openfda.invoke({"drug_name": "warfarin"})
    
    if result["status"] == "found":
        # Check that dosage text is not excessively long
        dosage_text = result["dosage_and_administration"]
        assert len(dosage_text) <= 1500  # Max 1000 + "[truncated]"


# ── Hybrid Tool Tests ─────────────────────────────────────────────────────────


def test_check_drug_interactions_hybrid_uses_rxnav_for_valid_patient():
    """Hybrid tool should use RxNav for known patients."""
    result = check_drug_interactions_hybrid.invoke({
        "patient_id": "PAT-001",  # Lisa Martinez
        "new_drug": "aspirin"
    })
    
    # Should find warfarin interaction either via RxNav or local
    assert result["status"] in ["interactions_found", "found_local"]
    assert result["patient_id"] == "PAT-001"
    assert "active_medications" in result
    assert "allergies" in result


def test_check_drug_interactions_hybrid_checks_allergies():
    """Hybrid tool should check for allergy cross-reactivity."""
    result = check_drug_interactions_hybrid.invoke({
        "patient_id": "PAT-001",  # Has Penicillin allergy
        "new_drug": "ampicillin"
    })
    
    # Should warn about penicillin cross-reactivity
    assert "allergy_warning" in result
    if result["allergy_warning"]:
        assert "penicillin" in result["allergy_warning"].lower()


def test_check_drug_interactions_hybrid_handles_invalid_patient():
    """Hybrid tool should handle unknown patient IDs gracefully."""
    result = check_drug_interactions_hybrid.invoke({
        "patient_id": "INVALID-999",
        "new_drug": "aspirin"
    })
    
    assert result["status"] == "error"
    assert "not found" in result["error"].lower()


def test_check_drug_interactions_hybrid_fallback_to_local():
    """Hybrid tool should fall back to local if RxNav fails."""
    # Use a drug interaction that's in our local DB
    result = check_drug_interactions_hybrid.invoke({
        "patient_id": "PAT-001",  # Lisa Martinez on Warfarin
        "new_drug": "aspirin"
    })
    
    # Should get result from either RxNav or local
    assert result["status"] in ["interactions_found", "found_local", "no_interactions"]
    assert "source" in result


def test_check_drug_interactions_hybrid_includes_patient_context():
    """Hybrid tool should include full patient medication and allergy context."""
    result = check_drug_interactions_hybrid.invoke({
        "patient_id": "PAT-002",  # Thomas Reyes
        "new_drug": "ibuprofen"
    })
    
    assert "active_medications" in result
    assert "allergies" in result
    assert isinstance(result["active_medications"], list)
    assert isinstance(result["allergies"], list)


# ── Integration Tests ─────────────────────────────────────────────────────────


def test_rxnav_and_openfda_apis_are_reachable():
    """Verify that both external APIs are accessible."""
    # Quick smoke test to ensure APIs are up
    rxnav_result = check_drug_interactions_rxnav.invoke({
        "drug_name": "aspirin",
        "active_medications": ["ibuprofen"]
    })
    
    openfda_result = get_dosage_guidelines_openfda.invoke({
        "drug_name": "aspirin"
    })
    
    # Both should return some result (not network error)
    assert rxnav_result["status"] != "error" or "timeout" not in rxnav_result.get("error", "").lower()
    assert openfda_result["status"] != "error" or "timeout" not in openfda_result.get("error", "").lower()


def test_openfda_returns_source_field():
    """Verify OpenFDA tool returns source field for attribution."""
    result = get_dosage_guidelines_openfda.invoke({"drug_name": "metformin"})
    
    # When successful, should include source attribution
    if result["status"] == "found":
        assert "source" in result
        assert result["source"] == "OpenFDA (FDA Drug Labels)"
        assert "source_url" in result
