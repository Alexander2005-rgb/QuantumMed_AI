from fastapi import APIRouter, HTTPException
from backend.services.cardiovascular_prediction_service import get_cardiovascular_prediction_service
from backend.services.model_registry import MultiDiseaseRegistry
from backend.api.schemas.cardiovascular import CardioRawFeatures

router = APIRouter(prefix="/api/cardiovascular", tags=["Cardiovascular Prediction"])


@router.get("/health")
def cardio_health():
    service = get_cardiovascular_prediction_service()
    return {
        "status": "healthy",
        "disease": "cardiovascular",
        "model_name": service.model_name,
        "model_version": service.version,
        "threshold": service.threshold
    }


@router.get("/features")
def cardio_features():
    from backend.services.cardiovascular_explainability_service import get_cardiovascular_explainability_service
    service = get_cardiovascular_explainability_service()
    return service.get_features()


@router.get("/models")
def cardio_models():
    return {
        "disease": "cardiovascular",
        "available_models": [
            {
                "slug": "hybrid-quantum",
                "name": "Hybrid Quantum-Classical Neural Network",
                "framework": "PyTorch + PennyLane",
                "status": "deployed",
                "accuracy": 0.7328,
                "roc_auc": 0.7961,
                "threshold": 0.5,
                "version": "1.0.0"
            },
            {
                "slug": "classical-dnn",
                "name": "Classical Deep Neural Network",
                "framework": "PyTorch",
                "status": "benchmark",
                "accuracy": 0.7315,
                "roc_auc": 0.7942,
                "threshold": 0.5,
                "version": "1.0.0"
            },
            {
                "slug": "qsvm",
                "name": "Quantum Support Vector Machine (QSVM)",
                "framework": "Qiskit Machine Learning",
                "status": "research",
                "accuracy": 0.7180,
                "threshold": 0.5,
                "version": "1.0.0"
            },
            {
                "slug": "vqc",
                "name": "Variational Quantum Classifier (VQC)",
                "framework": "Qiskit Machine Learning",
                "status": "research",
                "accuracy": 0.7050,
                "threshold": 0.5,
                "version": "1.0.0"
            },
            {
                "slug": "qnn",
                "name": "PennyLane Quantum Neural Network",
                "framework": "PennyLane",
                "status": "research",
                "accuracy": 0.7120,
                "threshold": 0.5,
                "version": "1.0.0"
            }
        ]
    }


@router.get("/metrics")
def cardio_metrics():
    return MultiDiseaseRegistry.get_cardiovascular_metrics()


@router.get("/benchmarking")
def cardio_benchmarking():
    return MultiDiseaseRegistry.get_cardiovascular_benchmarking()


@router.post("/predict")
def predict_cardio(request: CardioRawFeatures):
    service = get_cardiovascular_prediction_service()
    try:
        features_dict = request.dict()
        return service.predict(features_dict)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")
