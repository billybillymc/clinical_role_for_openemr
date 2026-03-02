#!/usr/bin/env python3
"""Deployment environment verification script.

Run this in Railway to verify environment variables are properly set.
Usage: python server/verify_env.py
"""
import os
import sys


def verify_environment():
    """Verify all required environment variables are set."""
    print("=" * 70)
    print("AgentForge Environment Verification")
    print("=" * 70)
    
    required_vars = {
        "GOOGLE_API_KEY": "Google Gemini API key for LLM",
        "LANGCHAIN_API_KEY": "LangSmith API key for tracing (optional)",
    }
    
    optional_vars = {
        "LANGCHAIN_PROJECT": "LangSmith project name",
        "LANGCHAIN_TRACING_V2": "Enable LangSmith tracing",
        "GEMINI_MODEL": "Gemini model to use",
        "PORT": "Server port",
    }
    
    all_ok = True
    
    print("\n[REQUIRED VARIABLES]")
    for var, desc in required_vars.items():
        value = os.getenv(var)
        if value:
            masked = f"{value[:8]}...{value[-4:]}" if len(value) > 12 else "***"
            print(f"  ✓ {var}: {masked} ({desc})")
        else:
            print(f"  ✗ {var}: NOT SET - {desc}")
            all_ok = False
    
    print("\n[OPTIONAL VARIABLES]")
    for var, desc in optional_vars.items():
        value = os.getenv(var)
        if value:
            print(f"  ✓ {var}: {value} ({desc})")
        else:
            print(f"  - {var}: not set ({desc})")
    
    # Check for ADC environment variables that should NOT be set
    print("\n[ADC DETECTION]")
    adc_vars = [
        "GOOGLE_APPLICATION_CREDENTIALS",
        "CLOUDSDK_CONFIG",
        "GCLOUD_PROJECT",
    ]
    
    for var in adc_vars:
        if var in os.environ:
            print(f"  ⚠ {var}: {os.getenv(var)} (should be unset for API key auth)")
            print(f"     → This may cause authentication to use GCE metadata instead of API key")
        else:
            print(f"  ✓ {var}: not set (good)")
    
    # Test loading settings
    print("\n[SETTINGS MODULE]")
    try:
        from server.config import settings
        print(f"  ✓ Settings loaded successfully")
        print(f"    - google_api_key: {'SET' if settings.google_api_key else 'NOT SET'}")
        print(f"    - google_api_key length: {len(settings.google_api_key)} chars")
        print(f"    - gemini_model: {settings.gemini_model}")
        print(f"    - langchain_tracing_v2: {settings.langchain_tracing_v2}")
        
        if not settings.google_api_key:
            print(f"  ✗ ERROR: settings.google_api_key is empty!")
            print(f"    Pydantic case_sensitive: {settings.model_config.get('case_sensitive', 'not set')}")
            all_ok = False
    except Exception as e:
        print(f"  ✗ Failed to load settings: {e}")
        import traceback
        traceback.print_exc()
        all_ok = False
    
    # Test Google auth
    print("\n[GOOGLE AUTH TEST]")
    try:
        import google.generativeai as genai
        # This will attempt to configure using the API key
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        print("  ✓ Google Generative AI configured with API key")
    except Exception as e:
        print(f"  ✗ Failed to configure Google auth: {e}")
        all_ok = False
    
    print("\n" + "=" * 70)
    if all_ok:
        print("✓ All checks passed!")
        return 0
    else:
        print("✗ Some checks failed. Review the output above.")
        return 1


if __name__ == "__main__":
    sys.exit(verify_environment())
