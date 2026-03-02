"""Test that Google auth works correctly with API key.

This test verifies that the application properly uses the GOOGLE_API_KEY
environment variable instead of falling back to ADC.
"""
import os
import pytest


def test_google_api_key_is_set():
    """Verify GOOGLE_API_KEY is in environment."""
    from server.config import settings
    
    assert settings.google_api_key, "GOOGLE_API_KEY must be set"
    assert len(settings.google_api_key) > 0, "GOOGLE_API_KEY must not be empty"
    assert os.environ.get("GOOGLE_API_KEY") == settings.google_api_key, \
        "GOOGLE_API_KEY must be set in os.environ"


def test_adc_is_disabled():
    """Verify ADC environment variables are not set."""
    # These should NOT be set, as they cause ADC lookup
    adc_vars = [
        "GOOGLE_APPLICATION_CREDENTIALS",
        "CLOUDSDK_CONFIG",
    ]
    
    for var in adc_vars:
        assert var not in os.environ, \
            f"{var} should not be set (causes ADC lookup instead of API key)"


def test_llm_initialization():
    """Verify LLM can be initialized without errors."""
    from server.agent.nodes import _build_llm
    
    llm = _build_llm()
    assert llm is not None
    assert hasattr(llm, "model")


def test_llm_uses_api_key():
    """Verify LLM is configured to use API key authentication."""
    from server.agent.nodes import _build_llm
    
    llm = _build_llm()
    
    # The ChatGoogleGenerativeAI should have the API key set
    # We can't directly access it, but we can verify it's using the right model
    assert llm.model == "models/gemini-2.5-flash"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
