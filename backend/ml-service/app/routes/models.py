from fastapi import APIRouter
from app.services.model_loader import get_model_registry
from app.schemas.predict import RESEARCH_DISCLAIMER


router = APIRouter(prefix="/internal", tags=["Internal Model Registry"])


@router.get("/models")
def get_models():
    """
    Returns internal model catalog and frozen checkpoint status
    """
    registry = get_model_registry()
    data = registry.list_available_models()
    return {
        "success": True,
        **data,
        "disclaimer": RESEARCH_DISCLAIMER
    }

