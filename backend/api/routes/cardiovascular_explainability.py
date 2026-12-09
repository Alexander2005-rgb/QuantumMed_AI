from fastapi import APIRouter, HTTPException, Query
from backend.services.cardiovascular_explainability_service import (
    get_cardiovascular_explainability_service
)
from backend.api.schemas.cardiovascular import (
    CardioExplainRequest,
    CardioExplainResponse
)

router = APIRouter(
    prefix="/api/cardiovascular/explainability",
    tags=["Cardiovascular Explainability"]
)


@router.get("/health")
def health():
    service = get_cardiovascular_explainability_service()
    return {
        "status": "ready",
        "disease": "cardiovascular",
        "model_name": service.model_name,
        "model_version": service.version,
        "background_samples": len(service.background_df),
        "mask_eval_budget": 115,
        "threshold": service.threshold,
    }


@router.get("/model")
def model_info():
    service = get_cardiovascular_explainability_service()
    return service.get_model_info()


@router.get("/features")
def features_info():
    service = get_cardiovascular_explainability_service()
    return service.get_features()


@router.get("/global")
def global_explanation():
    service = get_cardiovascular_explainability_service()
    try:
        return service.get_global_importance()
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Global explanation artefact has not been generated"
        )


@router.get("/precomputed")
def precomputed_explanations():
    service = get_cardiovascular_explainability_service()
    try:
        return service.get_precomputed_explanations()
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Precomputed explanations JSON not found"
        )


@router.post("/local", response_model=CardioExplainResponse)
def local_explanation(request: CardioExplainRequest):
    service = get_cardiovascular_explainability_service(enable_cache=bool(request.enable_cache))
    try:
        features_dict = request.features.dict()
        return service.explain_local(features_dict)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explainability execution failed: {str(e)}")
