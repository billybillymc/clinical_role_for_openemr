import os
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # LLM
    google_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # LangSmith (activated automatically by LangChain when set)
    langchain_api_key: str = ""
    langchain_project: str = "agentforce-819372"
    langchain_tracing_v2: str = "true"

    # OpenEMR
    openemr_base_url: str = ""
    openemr_client_id: str = ""
    openemr_client_secret: str = ""

    # EHR provider: "openemr" or "mock"
    ehr_provider: str = "openemr"

    # External APIs
    nasa_api_key: str = ""
    airnow_api_key: str = ""

    # Auth
    admin_email: str = "admin@clinic.local"
    jwt_secret: str = ""

    # Persistence
    db_path: str = ""  # SQLite path; defaults to server/agentforge.db

    # App
    cors_origins: list[str] = [
        "http://localhost:5173", 
        "http://localhost:3000",
        "https://agentforge-clinical.netlify.app"
    ]
    session_store_ttl_seconds: int = 3600

    model_config = {
        "env_file": str(Path(__file__).parent / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
        "case_sensitive": False  # Allow GOOGLE_API_KEY to match google_api_key
    }


# Initialize settings and immediately set environment variables for Google libraries
settings = Settings()

# CRITICAL FIX: Railway and other cloud providers set environment variables in uppercase
# If pydantic didn't pick them up, try to read directly from os.environ
if not settings.google_api_key and "GOOGLE_API_KEY" in os.environ:
    settings.google_api_key = os.environ["GOOGLE_API_KEY"]

if not settings.langchain_api_key and "LANGCHAIN_API_KEY" in os.environ:
    settings.langchain_api_key = os.environ["LANGCHAIN_API_KEY"]

if not settings.langchain_project and "LANGCHAIN_PROJECT" in os.environ:
    settings.langchain_project = os.environ["LANGCHAIN_PROJECT"]

if not settings.langchain_tracing_v2 and "LANGCHAIN_TRACING_V2" in os.environ:
    settings.langchain_tracing_v2 = os.environ["LANGCHAIN_TRACING_V2"]

if not settings.gemini_model and "GEMINI_MODEL" in os.environ:
    settings.gemini_model = os.environ["GEMINI_MODEL"]

if "EHR_PROVIDER" in os.environ:
    settings.ehr_provider = os.environ["EHR_PROVIDER"]

if not settings.admin_email and "ADMIN_EMAIL" in os.environ:
    settings.admin_email = os.environ["ADMIN_EMAIL"]

if not settings.jwt_secret and "JWT_SECRET" in os.environ:
    settings.jwt_secret = os.environ["JWT_SECRET"]

# Generate a random JWT secret if none provided
if not settings.jwt_secret:
    import secrets
    settings.jwt_secret = secrets.token_hex(32)

if not settings.openemr_base_url and "OPENEMR_BASE_URL" in os.environ:
    settings.openemr_base_url = os.environ["OPENEMR_BASE_URL"]

if not settings.openemr_client_id and "OPENEMR_CLIENT_ID" in os.environ:
    settings.openemr_client_id = os.environ["OPENEMR_CLIENT_ID"]

if not settings.openemr_client_secret and "OPENEMR_CLIENT_SECRET" in os.environ:
    settings.openemr_client_secret = os.environ["OPENEMR_CLIENT_SECRET"]

# External APIs
if not settings.nasa_api_key and "NASA_API_KEY" in os.environ:
    settings.nasa_api_key = os.environ["NASA_API_KEY"]

if not settings.airnow_api_key and "AIRNOW_API_KEY" in os.environ:
    settings.airnow_api_key = os.environ["AIRNOW_API_KEY"]

# Persistence
if not settings.db_path and "DB_PATH" in os.environ:
    settings.db_path = os.environ["DB_PATH"]

if not settings.db_path:
    settings.db_path = str(Path(__file__).parent / "agentforge.db")

# Ensure GOOGLE_API_KEY is available in os.environ for google-generativeai
if settings.google_api_key:
    os.environ["GOOGLE_API_KEY"] = settings.google_api_key
    # Prevent ADC (Application Default Credentials) lookup
    if "GOOGLE_APPLICATION_CREDENTIALS" in os.environ:
        del os.environ["GOOGLE_APPLICATION_CREDENTIALS"]

# CRITICAL: Ensure LangSmith environment variables are set in os.environ
# LangChain checks os.environ directly, not the pydantic settings object
if settings.langchain_api_key:
    os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key

if settings.langchain_project:
    os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project

if settings.langchain_tracing_v2:
    os.environ["LANGCHAIN_TRACING_V2"] = settings.langchain_tracing_v2
