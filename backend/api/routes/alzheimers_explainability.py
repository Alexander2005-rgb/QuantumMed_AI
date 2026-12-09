from fastapi import APIRouter, HTTPException, Query

from backend.api.schemas.alzheimers import (
    AlzheimersExplainRequest,
    AlzheimersExplainResponse,
    ConfigName,
)
from backend.explainability.alzheimers.frozen_model import CONFIGS
from backend.services.alzheimers_explainability_service import (
    ServiceBusyError,
    get_alzheimers_explainability_service,
)

router = APIRouter(
    prefix="/api/alzheimers/explainability",
    tags=["Alzheimer's Explainability"],
)


def _validate_config(configuration: str) -> str:
    if configuration not in CONFIGS:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid configuration '{configuration}'. Must be one of: {CONFIGS}",
        )
    return configuration


@router.get("/health")
def health():
    statuses = {}
    for cfg in CONFIGS:
        try:
            svc = get_alzheimers_explainability_service(cfg)
            statuses[cfg] = {
                "status": "ready",
                "model_architecture": svc.model_architecture,
                "model_version": svc.model_version,
                "background_samples": len(svc.background_df),
                "mask_eval_budget": svc.max_evals,
            }
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=f"Model or artefact unavailable: {exc}")
        except Exception:
            raise HTTPException(status_code=503, detail="Explainability service unavailable")
    return {"status": "ready", "disease": "alzheimers", "configurations": statuses}


@router.get("/configurations")
def list_configurations():
    return {
        "disease": "alzheimers",
        "configurations": [
            {
                "id": "full_assessment",
                "name": "Full Assessment",
                "raw_feature_count": 32,
                "encoded_feature_count": 38,
                "includes_cognitive_and_symptoms": True,
                "description": "Includes cognitive assessments (MMSE), functional assessments (ADL), and behavioural symptoms.",
            },
            {
                "id": "reduced_screening",
                "name": "Reduced Screening",
                "raw_feature_count": 22,
                "encoded_feature_count": 28,
                "includes_cognitive_and_symptoms": False,
                "description": "Excludes cognitive, functional, and symptom-related features. Research prototype only; not a clinically validated predictor of future Alzheimer's onset.",
            },
        ],
    }


@router.get("/model")
def model_info(configuration: ConfigName = Query("full_assessment")):
    _validate_config(configuration)
    try:
        svc = get_alzheimers_explainability_service(configuration)
        return svc.get_model_info()
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model artefacts unavailable")
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to retrieve model metadata")


@router.get("/features")
def features_info(configuration: ConfigName = Query("full_assessment")):
    _validate_config(configuration)
    try:
        svc = get_alzheimers_explainability_service(configuration)
        return {
            "disease": "alzheimers",
            "configuration": configuration,
            "feature_count": len(svc.raw_features),
            "features": svc.get_features(),
        }
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Feature metadata unavailable")
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to retrieve feature schema")


@router.get("/global")
def global_explanation(configuration: ConfigName = Query("full_assessment")):
    _validate_config(configuration)
    try:
        svc = get_alzheimers_explainability_service(configuration)
        return svc.get_global_importance()
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Global explanation artefact unavailable")
    except Exception:
        raise HTTPException(status_code=500, detail="Failed to retrieve global explanation")


@router.post("/local", response_model=AlzheimersExplainResponse)
def local_explanation(request: AlzheimersExplainRequest):
    try:
        svc = get_alzheimers_explainability_service(
            request.configuration, enable_cache=request.enable_cache
        )
        return svc.explain_local(request.features, enable_cache=request.enable_cache)
    except ServiceBusyError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model or background artefact unavailable")
    except Exception:
        raise HTTPException(status_code=500, detail="Explainability computation failed")
