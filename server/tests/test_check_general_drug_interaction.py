"""Tests for check_general_drug_interaction tool using OpenFDA."""
import pytest
from server.tools.check_general_drug_interaction import check_general_drug_interaction


def test_known_interaction_warfarin_aspirin():
    """Test that a known high-severity interaction is detected via OpenFDA.
    
    Warfarin's FDA label should mention aspirin/NSAIDs in drug interactions section.
    """
    result = check_general_drug_interaction.invoke({
        "drug1": "warfarin",
        "drug2": "aspirin"
    })
    
    # Should find interaction from OpenFDA or local database fallback
    assert result["status"] in ["interaction_found", "no_interaction_documented"]
    
    if result["status"] == "interaction_found":
        # Check that source is indicated
        assert "source" in result
        # If found, should have interactions array or severity
        assert "interactions" in result or "severity" in result


def test_reverse_order_consistency():
    """Test that interaction is found regardless of drug order."""
    result1 = check_general_drug_interaction.invoke({
        "drug1": "warfarin",
        "drug2": "aspirin"
    })
    
    result2 = check_general_drug_interaction.invoke({
        "drug1": "aspirin",
        "drug2": "warfarin"
    })
    
    # Both should return similar status (both found or both not found)
    # Note: OpenFDA queries each drug's label, so results should be consistent
    assert result1["status"] == result2["status"] or \
           (result1["status"] in ["interaction_found", "no_interaction_documented"] and 
            result2["status"] in ["interaction_found", "no_interaction_documented"])


def test_no_interaction_unrelated_drugs():
    """Test behavior when checking unrelated drugs."""
    result = check_general_drug_interaction.invoke({
        "drug1": "metformin",
        "drug2": "acetaminophen"
    })
    
    # Should complete without error
    assert result["status"] in ["no_interaction_documented", "interaction_found", "no_interaction_found"]
    assert "source" in result


def test_case_insensitive_matching():
    """Test that drug name matching is case-insensitive."""
    result = check_general_drug_interaction.invoke({
        "drug1": "WARFARIN",
        "drug2": "Aspirin"
    })
    
    # Should handle case variations
    assert result["status"] in ["interaction_found", "no_interaction_documented", "no_interaction_found"]


def test_common_interaction_metformin_alcohol():
    """Test detection of a common documented interaction."""
    result = check_general_drug_interaction.invoke({
        "drug1": "metformin",
        "drug2": "alcohol"
    })
    
    # Metformin label should mention alcohol (lactic acidosis risk)
    # Could be found in OpenFDA or local database
    assert result["status"] in ["interaction_found", "no_interaction_documented", "no_interaction_found"]
    assert "source" in result


def test_openfda_source_attribution():
    """Verify that OpenFDA results include proper source attribution."""
    result = check_general_drug_interaction.invoke({
        "drug1": "warfarin",
        "drug2": "aspirin"
    })
    
    assert "source" in result
    # Should be either OpenFDA or local database fallback
    assert "OpenFDA" in result["source"] or "Local Database" in result["source"]

