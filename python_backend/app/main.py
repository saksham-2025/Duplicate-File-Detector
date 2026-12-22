"""FastAPI application entry point for the DupDetect AI backend."""

from fastapi import FastAPI

APP_TITLE = "DupDetect AI API"
APP_VERSION = "0.1.0"
SERVICE_NAME = "DupDetect AI Backend"

app = FastAPI(title=APP_TITLE, version=APP_VERSION)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service health metadata for readiness checks."""
    return {
        "status": "healthy",
        "service": SERVICE_NAME,
        "version": APP_VERSION,
    }
