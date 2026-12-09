from fastapi import APIRouter
from backend.services.model_registry import MultiDiseaseRegistry

router = APIRouter(prefix="/api/diseases", tags=["Multi-Disease Overview"])


@router.get("")
def list_diseases():
    return {
        "success": True,
        "count": 2,
        "data": MultiDiseaseRegistry.get_diseases()
    }
