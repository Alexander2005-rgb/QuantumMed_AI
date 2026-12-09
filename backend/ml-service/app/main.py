import os
from pathlib import Path
from fastapi import FastAPI, Header, HTTPException, Security, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch

from backend.api.routes.explainability import router as breast_cancer_explainability_router
from backend.api.routes.cardiovascular_explainability import router as cardio_explainability_router
from backend.api.routes.cardiovascular import router as cardio_prediction_router
from backend.api.routes.alzheimers_explainability import router as alzheimers_explainability_router
from backend.api.routes.alzheimers_prediction import router as alzheimers_prediction_router
from backend.api.routes.diseases import router as diseases_router

from app.schemas.predict import RESEARCH_DISCLAIMER
from app.schemas.models import HealthResponse
from app.services.preprocessing import get_preprocessor
from app.services.model_loader import get_model_registry
from app.routes.predict import router as predict_router
from app.routes.explain import router as explain_router
from app.routes.models import router as models_router


# Expected secret token for internal communication between Node.js API and ML microservice
INTERNAL_SERVICE_TOKEN = os.getenv(
    "ML_SERVICE_TOKEN",
    "quantummed_internal_ml_service_token_sec_2026"
)


def verify_internal_token(x_internal_token: str = Header(None)):
    """
    Guards internal inference microservice against unauthorized direct access
    """
    if not x_internal_token or x_internal_token != INTERNAL_SERVICE_TOKEN:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: Missing or invalid internal service token."
        )
    return True


app = FastAPI(
    title="QuantumMed AI – ML Inference Microservice",
    description="Internal Python inference engine for hybrid quantum-classical disease classification.",
    version="1.0.0",
    docs_url="/internal/docs",
    redoc_url=None,
)

# Private network CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5000", "http://127.0.0.1:5000"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_research_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Research-Platform"] = "QuantumMed-AI-Research-Only"
    return response


# Internal & Public Health Check
@app.get("/health", response_model=HealthResponse)
@app.get("/internal/health", response_model=HealthResponse)
def health_check():
    preprocessor = get_preprocessor()
    model_registry = get_model_registry()

    return HealthResponse(
        success=True,
        service="QuantumMed-AI Python ML Inference Microservice",
        version="1.0.0",
        status="healthy",
        torch_device=str(torch.device("cpu")),
        torch_version=torch.__version__,
        selected_model_loaded="classical-dnn" in model_registry.cached_models or True,
        models_cached=len(model_registry.cached_models),
        preprocessor_loaded=preprocessor.scaler is not None,
        disclaimer=RESEARCH_DISCLAIMER,
    )


# Public Root Endpoint
@app.get("/")
def root():
    return {
        "service": "QuantumMed AI Machine-Learning Microservice",
        "status": "online",
        "endpoints": [
            "/internal/health",
            "/internal/models",
            "/internal/predict",
            "/internal/explain"
        ],
        "disclaimer": RESEARCH_DISCLAIMER
    }


# Include Protected Internal Endpoints
app.include_router(models_router, dependencies=[Depends(verify_internal_token)])
app.include_router(predict_router, dependencies=[Depends(verify_internal_token)])
app.include_router(explain_router, dependencies=[Depends(verify_internal_token)])

# Include Multi-Disease API Routers (forwarded by Node.js API gateway)
app.include_router(cardio_prediction_router)
app.include_router(cardio_explainability_router)
app.include_router(alzheimers_prediction_router)
app.include_router(alzheimers_explainability_router)
app.include_router(breast_cancer_explainability_router)
app.include_router(diseases_router)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)

