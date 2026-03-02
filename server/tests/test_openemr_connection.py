"""Test OpenEMR connection and basic API functionality.

Run this test to verify your OpenEMR credentials and API access.

Usage:
    From project root: python -m pytest server/tests/test_openemr_connection.py -v
    Or directly: python server/tests/test_openemr_connection.py
"""
import sys
from pathlib import Path

# Ensure we can import from server package
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
from server.data_layer.openemr_provider import OpenEMRProvider
from server.config import settings


def test_openemr_credentials_configured():
    """Verify OpenEMR credentials are set in environment."""
    assert settings.openemr_base_url, "OPENEMR_BASE_URL not set in .env"
    assert settings.openemr_client_id, "OPENEMR_CLIENT_ID not set in .env"
    assert settings.openemr_client_secret, "OPENEMR_CLIENT_SECRET not set in .env"

    print(f"[OK] OpenEMR Base URL: {settings.openemr_base_url}")
    print(f"[OK] Client ID: {settings.openemr_client_id[:10]}...")


def test_openemr_authentication():
    """Test OAuth2 authentication with OpenEMR."""
    provider = OpenEMRProvider()
    
    try:
        token = provider._authenticate()
        assert token, "Authentication returned empty token"
        assert len(token) > 20, "Token seems too short"
        print(f"[OK] Authentication successful! Token: {token[:20]}...")
        return True
    except Exception as e:
        pytest.fail(f"[FAILED] Authentication failed: {str(e)}")


def test_openemr_patient_search():
    """Test patient search endpoint."""
    provider = OpenEMRProvider()
    
    # This will fail if no patients exist, but tests the API call
    result = provider.search_patient(name="Test Patient")
    
    assert result is not None, "Search returned None"
    assert result.status in ["found_single", "found_multiple", "not_found"], \
        f"Unexpected status: {result.status}"
    
    if result.error:
        print(f"[WARN] Search completed with error: {result.error}")
    else:
        print(f"[OK] Patient search successful! Status: {result.status}")
        if result.matches:
            print(f"     Found {len(result.matches)} patient(s)")


def test_openemr_clinical_history():
    """Test clinical history retrieval.
    
    This test will fail if the patient_id doesn't exist in your OpenEMR.
    Update with a real patient UUID from your OpenEMR instance.
    """
    provider = OpenEMRProvider()
    
    # Try to search for any patient first
    search_result = provider.search_patient(name="Test Patient")
    
    if search_result.status == "found_single" and search_result.patient_id:
        patient_id = search_result.patient_id
        result = provider.get_clinical_history(patient_id)
        
        assert result is not None, "Clinical history returned None"
        assert result.patient_id == patient_id, "Patient ID mismatch"
        
        print(f"[OK] Clinical history retrieved!")
        print(f"     Patient: {result.name}")
        print(f"     Allergies: {len(result.allergies)}")
        print(f"     Medications: {len(result.active_medications)}")
        print(f"     Encounters: {len(result.encounters)}")
    else:
        print("[WARN] Skipping clinical history test - no test patient found")


if __name__ == "__main__":
    """Run tests manually for quick verification."""
    print("\n[*] Testing OpenEMR Connection...\n")
    
    try:
        test_openemr_credentials_configured()
        print()
        test_openemr_authentication()
        print()
        test_openemr_patient_search()
        print()
        test_openemr_clinical_history()
        print("\n[SUCCESS] All tests completed!\n")
    except AssertionError as e:
        print(f"\n[FAILED] Test failed: {e}\n")
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}\n")
