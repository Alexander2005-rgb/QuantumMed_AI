import time
import sys
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend" / "ml" / "cardiovascular"))
sys.path.insert(0, str(ROOT / "backend" / "quantum_ml" / "cardiovascular"))
sys.path.insert(0, str(ROOT / "backend" / "benchmarking" / "cardiovascular"))
sys.path.insert(0, str(ROOT / "backend" / "explainability" / "cardiovascular"))

from backend.explainability.cardiovascular.frozen_model import (
    FrozenCardiovascularModel,
    RAW_FEATURES,
    FEATURE_LABELS,
)


class CardiovascularPredictionService:
    """
    Fast inference service using the frozen hybrid quantum-classical model.
    Validates the 11 raw inputs, preprocesses using the fitted pipeline,
    and executes PyTorch inference.
    """

    def __init__(self):
        self.lock = Lock()
        self.model = FrozenCardiovascularModel()
        self.model_name = self.model.model_name
        self.version = self.model.manifest.get("version", "1.0.0")
        self.threshold = self.model.threshold

    def predict(self, features_dict: Dict[str, float]) -> Dict[str, Any]:
        # Validate features
        missing = [f for f in RAW_FEATURES if f not in features_dict]
        if missing:
            raise ValueError(f"Missing required cardiovascular features: {missing}")

        for k, v in features_dict.items():
            if not np.isfinite(v):
                raise ValueError(f"Feature '{k}' must be a finite number.")

        if features_dict["ap_hi"] <= features_dict["ap_lo"]:
            raise ValueError(
                f"Systolic BP ({features_dict['ap_hi']}) must be strictly greater than Diastolic BP ({features_dict['ap_lo']})."
            )

        row_df = pd.DataFrame([{f: float(features_dict[f]) for f in RAW_FEATURES}])

        start_time = time.perf_counter()
        with self.lock:
            prob = float(self.model.predict_proba(row_df)[0])
        inference_time_ms = (time.perf_counter() - start_time) * 1000.0

        predicted_class = 1 if prob >= self.threshold else 0
        predicted_label = "Cardiovascular Disease Present" if predicted_class == 1 else "Negative / Low Risk"

        return {
            "disease_slug": "cardiovascular",
            "model_slug": "hybrid-quantum",
            "model_name": "Hybrid Quantum-Classical Neural Network",
            "model_version": self.version,
            "predicted_class": predicted_class,
            "predicted_label": predicted_label,
            "positive_probability": prob,
            "negative_probability": 1.0 - prob,
            "probability": prob,
            "threshold": self.threshold,
            "inference_time_ms": round(inference_time_ms, 2),
            "device": "cpu",
            "research_disclaimer": "Research and benchmarking platform only; not certified for clinical diagnosis."
        }


_prediction_instance = None
_pred_lock = Lock()


def get_cardiovascular_prediction_service() -> CardiovascularPredictionService:
    global _prediction_instance
    if _prediction_instance is None:
        with _pred_lock:
            if _prediction_instance is None:
                _prediction_instance = CardiovascularPredictionService()
    return _prediction_instance
