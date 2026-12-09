from fastapi import APIRouter, HTTPException, Query

from backend.api.schemas.alzheimers import (
    AlzheimersPredictRequest,
    AlzheimersPredictResponse,
    ConfigName,
)
from backend.explainability.alzheimers.frozen_model import CONFIGS, DISCLAIMER
from backend.services.alzheimers_explainability_service import get_alzheimers_explainability_service
from backend.services.alzheimers_prediction_service import get_alzheimers_prediction_service
from backend.services.model_registry import MultiDiseaseRegistry

router = APIRouter(prefix="/api/alzheimers", tags=["Alzheimer's Prediction"])


@router.get("/health")
def alzheimers_health():
    configs_status = {}
    for cfg in CONFIGS:
        try:
            svc = get_alzheimers_prediction_service(cfg)
            configs_status[cfg] = {
                "status": "healthy",
                "model_architecture": svc.model_architecture,
                "model_version": svc.model_version,
                "threshold": svc.threshold,
            }
        except Exception:
            raise HTTPException(status_code=503, detail=f"Model unavailable for configuration '{cfg}'")
    return {
        "status": "healthy",
        "disease": "alzheimers",
        "configurations": configs_status,
        "research_disclaimer": DISCLAIMER,
    }


@router.get("/configurations")
def alzheimers_configurations():
    return {
        "disease": "alzheimers",
        "configurations": [
            {
                "id": "full_assessment",
                "name": "Full Assessment",
                "raw_feature_count": 32,
                "encoded_feature_count": 38,
                "selected_model": get_alzheimers_prediction_service("full_assessment").model_name,
                "model_architecture": get_alzheimers_prediction_service("full_assessment").model_architecture,
                "model_version": get_alzheimers_prediction_service("full_assessment").model_version,
                "includes_cognitive_and_symptoms": True,
            },
            {
                "id": "reduced_screening",
                "name": "Reduced Screening",
                "raw_feature_count": 22,
                "encoded_feature_count": 28,
                "selected_model": get_alzheimers_prediction_service("reduced_screening").model_name,
                "model_architecture": get_alzheimers_prediction_service("reduced_screening").model_architecture,
                "model_version": get_alzheimers_prediction_service("reduced_screening").model_version,
                "includes_cognitive_and_symptoms": False,
                "clinical_note": "Excludes cognitive, functional, and symptom features; not a clinically validated predictor of future Alzheimer's onset.",
            },
        ],
    }


@router.get("/features")
def alzheimers_features(configuration: ConfigName = Query("full_assessment")):
    try:
        svc = get_alzheimers_explainability_service(configuration)
        return {
            "disease": "alzheimers",
            "configuration": configuration,
            "feature_count": len(svc.raw_features),
            "features": svc.get_features(),
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Feature metadata unavailable")


@router.get("/models")
def alzheimers_models():
    return MultiDiseaseRegistry.get_alzheimers_models()


@router.get("/metrics")
def alzheimers_metrics(configuration: ConfigName = Query("full_assessment")):
    return MultiDiseaseRegistry.get_alzheimers_metrics(configuration)


@router.get("/benchmarking")
def alzheimers_benchmarking():
    return MultiDiseaseRegistry.get_alzheimers_benchmarking()


@router.post("/predict", response_model=AlzheimersPredictResponse)
def predict_alzheimers(request: AlzheimersPredictRequest):
    try:
        svc = get_alzheimers_prediction_service(request.configuration)
        return svc.predict(request.features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model artefacts unavailable")
    except Exception:
        raise HTTPException(status_code=500, detail="Inference execution failed")
