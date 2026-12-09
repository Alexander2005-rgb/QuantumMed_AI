import time
from typing import Dict, List, Optional, Any
import numpy as np
import torch

from app.services.preprocessing import get_preprocessor
from app.services.model_loader import get_model_registry
from app.schemas.predict import PredictionResponse, RESEARCH_DISCLAIMER


def execute_inference(
    disease_slug: str = "breast-cancer-wdbc",
    model_slug: str = "classical-dnn",
    raw_features: Optional[Dict[str, float]] = None,
    preprocessed_features: Optional[List[float]] = None,
) -> PredictionResponse:
    """
    Executes frozen model inference with strict validation and preprocessor compatibility
    """
    preprocessor = get_preprocessor()
    model_registry = get_model_registry()

    # 1. Prepare standardized input features
    if raw_features is not None:
        X_raw = preprocessor.validate_and_order_raw_features(raw_features)
        X_scaled = preprocessor.transform_classical(X_raw)
    elif preprocessed_features is not None:
        if len(preprocessed_features) != len(preprocessor.feature_order):
            raise ValueError(
                f"Expected {len(preprocessor.feature_order)} preprocessed features, "
                f"received {len(preprocessed_features)}."
            )
        arr = np.array(preprocessed_features, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("Preprocessed features contain non-finite numbers (NaN or Inf).")
        X_scaled = arr.reshape(1, -1)
    else:
        raise ValueError("Either raw_features or preprocessed_features must be supplied.")

    # 2. Retrieve model checkpoint and metadata
    model, metadata = model_registry.get_model(model_slug)
    framework = metadata["framework"]
    threshold = metadata.get("threshold", 0.5)

    start_time = time.perf_counter()

    # 3. Perform inference
    if framework == "pytorch":
        with torch.no_grad():
            tensor_in = torch.from_numpy(X_scaled)
            output = model(tensor_in)
            # Ensure scalar output probability
            if output.ndim > 0 and output.numel() == 1:
                logits = output.item()
            else:
                logits = output[0].item()

            prob = float(torch.sigmoid(torch.tensor(logits)).item())

    elif framework in ["scikit-learn", "xgboost"]:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_scaled)
            prob = float(probs[0, 1])
        elif hasattr(model, "decision_function"):
            score = float(model.decision_function(X_scaled)[0])
            prob = float(1.0 / (1.0 + np.exp(-score)))
        else:
            pred = int(model.predict(X_scaled)[0])
            prob = float(pred)

    else:
        raise NotImplementedError(f"Framework '{framework}' is not configured for direct inference.")

    inference_time_ms = round((time.perf_counter() - start_time) * 1000, 2)

    # 4. Apply frozen classification threshold
    predicted_class = 1 if prob >= threshold else 0
    predicted_label = "Malignant" if predicted_class == 1 else "Benign"

    return PredictionResponse(
        success=True,
        predicted_class=predicted_class,
        predicted_label=predicted_label,
        prediction_score=round(prob, 4),
        classification_threshold=threshold,
        disease_slug=disease_slug,
        model_slug=metadata["slug"],
        model_name=metadata["name"],
        model_type=metadata["type"],
        framework=framework,
        features_used=X_scaled.shape[1],
        inference_time_ms=inference_time_ms,
        disclaimer=RESEARCH_DISCLAIMER,
    )

