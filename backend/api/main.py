from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes.explainability import router as breast_cancer_explainability_router
from backend.api.routes.cardiovascular_explainability import router as cardio_explainability_router
from backend.api.routes.cardiovascular import router as cardio_prediction_router
from backend.api.routes.alzheimers_explainability import router as alzheimers_explainability_router
from backend.api.routes.alzheimers_prediction import router as alzheimers_prediction_router
from backend.api.routes.diseases import router as diseases_router

app = FastAPI(
    title="QuantumMed AI Multi-Disease Research Platform",
    description=(
        "Hybrid Quantum-Classical Disease Detection & Explainable AI Research Platform "
        "supporting Breast Cancer (WDBC), Cardiovascular Disease, and Alzheimer's Disease."
    ),
    version="1.1.0"
)

# Enable CORS for local development and client dashboards
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"]
)

# Include Routers
app.include_router(breast_cancer_explainability_router)
app.include_router(cardio_explainability_router)
app.include_router(cardio_prediction_router)
app.include_router(alzheimers_explainability_router)
app.include_router(alzheimers_prediction_router)
app.include_router(diseases_router)


@app.get("/")
def root():
    return {
        "project": "QuantumMed AI",
        "version": "1.1.0",
        "status": "running",
        "research_only": True,
        "supported_diseases": ["breast-cancer-wdbc", "cardiovascular", "alzheimers"]
    }
