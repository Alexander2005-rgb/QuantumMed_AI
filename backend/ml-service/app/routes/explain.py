from fastapi import APIRouter, HTTPException
from app.schemas.predict import ExplanationRequest, ExplanationResponse
from app.services.shap_service import get_shap_service


router = APIRouter(prefix="/internal", tags=["Internal Explainability"])


@router.post("/explain", response_model=ExplanationResponse)
def explain(request: ExplanationRequest):
    """
    Computes SHAP feature attribution for local instance explanation
    """
    try:
        service = get_shap_service()
        preprocessor = service.preprocessor

        # If raw_features dict or features dict is supplied, validate & transform to 30 scaled features
        raw = request.raw_features or (request.features if isinstance(request.features, dict) else None)
        if raw is not None:
            X_raw = preprocessor.validate_and_order_raw_features(raw)
            X_scaled = preprocessor.transform_classical(X_raw)
            feature_list = X_scaled[0].tolist()
        elif isinstance(request.features, list):
            feature_list = [float(x) for x in request.features]
        else:
            raise ValueError("Features must be supplied as a dictionary of 30 features or list of 30 values.")

        response = service.compute_local_explanation(
            features=feature_list,
            top_n=request.top_n
        )
        return response
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"SHAP explanation computation failed: {str(e)}"
        )

