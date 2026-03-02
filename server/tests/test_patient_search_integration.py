"""Integration test for patient search with OpenEMR.

This test verifies that the agent's search_patient tool can successfully
find patients in the live OpenEMR instance.

Usage:
    python -m pytest server/tests/test_patient_search_integration.py -v -s
"""
import sys
from pathlib import Path

# Ensure we can import from server package
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
from server.data_layer.openemr_provider import OpenEMRProvider
from server.tools.search_patient import search_patient


class TestPatientSearchIntegration:
    """Integration tests for patient search against live OpenEMR."""
    
    def test_search_patient_tool_finds_sarah_johnson(self):
        """Test that search_patient tool finds Sarah Johnson (multiple matches)."""
        result = search_patient.invoke({"name": "Sarah Johnson"})
        
        assert result["status"] == "found_multiple", \
            f"Expected 'found_multiple', got '{result['status']}'"
        assert len(result["matches"]) == 2, \
            f"Expected 2 matches, got {len(result['matches'])}"
        
        # Verify both patients are named Sarah Johnson
        for match in result["matches"]:
            assert "Sarah" in match["name"]
            assert "Johnson" in match["name"]
            assert match["patient_id"], "Patient ID should not be empty"
            assert match["dob"], "DOB should not be empty"
    
    def test_search_patient_with_dob_returns_single_match(self):
        """Test that providing DOB disambiguates multiple matches."""
        result = search_patient.invoke({"name": "Sarah Johnson", "dob": "1992-03-12"})
        
        assert result["status"] == "found_single", \
            f"Expected 'found_single', got '{result['status']}'"
        assert result["patient_id"] == "a12865c4-4e9a-440e-9c83-2f085f8a1f64", \
            "Unexpected patient ID"
        assert result["matches"][0]["dob"] == "1992-03-12", \
            "DOB should match search parameter"
    
    def test_search_patient_with_wrong_dob_returns_not_found(self):
        """Test that incorrect DOB returns no results."""
        result = search_patient.invoke({"name": "Sarah Johnson", "dob": "2000-01-01"})
        
        assert result["status"] == "not_found", \
            f"Expected 'not_found', got '{result['status']}'"
        assert result.get("error"), "Should have error message"
    
    def test_search_nonexistent_patient(self):
        """Test that searching for nonexistent patient returns not_found."""
        result = search_patient.invoke({"name": "Nonexistent Patient Name XYZ"})
        
        assert result["status"] == "not_found", \
            f"Expected 'not_found', got '{result['status']}'"
        assert result.get("error"), "Should have error message"
    
    def test_openemr_provider_directly(self):
        """Test OpenEMRProvider class directly."""
        provider = OpenEMRProvider()
        
        # Test single name search
        result = provider.search_patient(name="Sarah")
        assert result.status == "found_multiple"
        assert len(result.matches) >= 2
        
        # Test full name search
        result = provider.search_patient(name="Sarah Johnson")
        assert result.status == "found_multiple"
        assert len(result.matches) == 2
        
        # Test with DOB
        result = provider.search_patient(name="Sarah Johnson", dob="1992-03-12")
        assert result.status == "found_single"
        assert result.patient_id == "a12865c4-4e9a-440e-9c83-2f085f8a1f64"


if __name__ == "__main__":
    """Run tests directly for quick verification."""
    print("\n" + "="*70)
    print("Patient Search Integration Tests")
    print("="*70 + "\n")
    
    test_class = TestPatientSearchIntegration()
    
    tests = [
        ("Search for Sarah Johnson (multiple matches)", 
         test_class.test_search_patient_tool_finds_sarah_johnson),
        ("Search with DOB (single match)", 
         test_class.test_search_patient_with_dob_returns_single_match),
        ("Search with wrong DOB (not found)", 
         test_class.test_search_patient_with_wrong_dob_returns_not_found),
        ("Search nonexistent patient", 
         test_class.test_search_nonexistent_patient),
        ("Test OpenEMRProvider directly", 
         test_class.test_openemr_provider_directly),
    ]
    
    passed = 0
    failed = 0
    
    for name, test_func in tests:
        try:
            print(f"Running: {name}...", end=" ")
            test_func()
            print("[PASS]")
            passed += 1
        except AssertionError as e:
            print(f"[FAIL] {e}")
            failed += 1
        except Exception as e:
            print(f"[ERROR] {e}")
            failed += 1
    
    print("\n" + "="*70)
    print(f"Results: {passed} passed, {failed} failed")
    print("="*70 + "\n")
    
    if failed > 0:
        exit(1)
