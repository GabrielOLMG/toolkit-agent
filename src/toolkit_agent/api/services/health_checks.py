import os
import uuid
import requests

from fastapi import APIRouter


# ==============================================
# Settings
# ==============================================
router = APIRouter()

# ==============================================
# Endpoints
# ==============================================
@router.get(
    path="/health_checks/is_fastapi_running",
)
def is_fastapi_running():
    return {"status": "SUCCESS", "uuid": str(uuid.uuid4())}

@router.get(
    path="/health_checks/is_ollama_running",
)
def is_ollama_running():
    ollama_url = os.getenv("OLLAMA_URL")
    ollama_status = "DOWN"

    try:
        response = requests.get(f"{ollama_url}/api/tags", timeout=2.0)
        if response.status_code == 200:
            ollama_status = "UP"
    except Exception:
        ollama_status = "DOWN"

    return {
        "status": "SUCCESS",
        "ollama": {
            "status": ollama_status,
            "url": ollama_url
        }
    }

@router.get(
    path="/health_checks/is_database_running",
)
def is_database_running():
    db_status = "DOWN"

    return {
        "status": "SUCCESS",
        "database": {
            "status": db_status
        }
    }