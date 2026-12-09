from fastapi import APIRouter, HTTPException, Depends
from app.schemas.predict import PredictionRequest, PredictionResponse
from app.services.inference import execute_inference


router = APIRouter(prefix="/internal", tags=["Internal Inference"])


@router.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """
    Executes model inference using frozen checkpoints and preprocessors
    """
    try:
        response = execute_inference(
            disease_slug=request.disease_slug,
            model_slug=request.model_slug,
            raw_features=request.raw_features,
            preprocessed_features=request.preprocessed_features,
        )
        return response
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Inference execution failed: {str(e)}"
        )

