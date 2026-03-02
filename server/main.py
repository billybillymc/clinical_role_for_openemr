"""Clinical Role — FastAPI application entry point.

LangSmith tracing is activated automatically when the following env vars are set:
  LANGCHAIN_TRACING_V2=true
  LANGCHAIN_API_KEY=<your-key>
  LANGCHAIN_PROJECT=agentforce-819372
No additional imports are required — LangChain detects them at startup.
"""
import logging

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from server.api.routes import router
from server.api.auth_routes import router as auth_router
from server.api.admin_routes import router as admin_router
from server.config import settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Clinical Role",
    description=(
        "Provider-facing AI assistant for clinical decision support. "
        "Powered by Gemini 2.5 Flash + LangGraph."
    ),
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")
app.include_router(auth_router, prefix="/api/v1")
app.include_router(admin_router, prefix="/api/v1")


@app.on_event("startup")
async def on_startup() -> None:
    import os
    
    from server.api.auth import seed_admin
    seed_admin()

    logger.info("Clinical Role starting up")
    logger.info("LLM: %s", settings.gemini_model)
    
    # Debug: Show what environment variables are actually set
    logger.info("Environment check:")
    logger.info("  - GOOGLE_API_KEY in os.environ: %s", "GOOGLE_API_KEY" in os.environ)
    logger.info("  - settings.google_api_key set: %s", bool(settings.google_api_key))
    
    # Verify API key is configured
    if not settings.google_api_key:
        logger.error("GOOGLE_API_KEY is not set! Application will fail.")
        logger.error("Available environment variables: %s", 
                    [k for k in os.environ.keys() if 'GOOGLE' in k or 'API' in k])
        raise ValueError("GOOGLE_API_KEY environment variable is required")
    
    # Set environment variable for google-generativeai library
    os.environ["GOOGLE_API_KEY"] = settings.google_api_key
    
    # Disable ADC lookup to prevent GCE metadata service calls
    if "GOOGLE_APPLICATION_CREDENTIALS" in os.environ:
        logger.warning("Unsetting GOOGLE_APPLICATION_CREDENTIALS to use API key authentication")
        del os.environ["GOOGLE_APPLICATION_CREDENTIALS"]
    
    logger.info("Google API key configured (length: %d characters)", len(settings.google_api_key))
    
    # LangSmith tracing status
    langsmith_enabled = (
        os.environ.get("LANGCHAIN_TRACING_V2", "").lower() == "true" 
        and bool(os.environ.get("LANGCHAIN_API_KEY"))
    )
    if langsmith_enabled:
        logger.info("✓ LangSmith tracing ENABLED (project: %s)", 
                   os.environ.get("LANGCHAIN_PROJECT", "default"))
    else:
        logger.warning("✗ LangSmith tracing DISABLED")
        if not os.environ.get("LANGCHAIN_API_KEY"):
            logger.warning("  Reason: LANGCHAIN_API_KEY not set in environment")
        if os.environ.get("LANGCHAIN_TRACING_V2", "").lower() != "true":
            logger.warning("  Reason: LANGCHAIN_TRACING_V2=%s (expected 'true')", 
                          os.environ.get("LANGCHAIN_TRACING_V2"))


if __name__ == "__main__":
    uvicorn.run("server.main:app", host="0.0.0.0", port=8000, reload=True)
