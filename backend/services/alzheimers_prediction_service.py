import sys
import time
from pathlib import Path
from threading import Lock, RLock
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.explainability.alzheimers.frozen_model import (
    CONFIGS,
    DISCLAIMER,
    FrozenAlzheimersModel,
)
from backend.ml.alzheimers.inspect_dataset import CATEGORY_CODES, NUMERIC_RANGES

# Shared singleton cache for frozen models (used by both prediction & explainability)
_MODEL_INSTANCES: Dict[str, FrozenAlzheimersModel] = {}
_MODEL_LOCK = RLock()


def get_frozen_alzheimers_model(configuration: str) -> FrozenAlzheimersModel:
    """Lazy-loaded, thread-safe singleton for FrozenAlzheimersModel per configuration."""
    if configuration not in CONFIGS:
        raise ValueError(f"Unsupported Alzheimer's configuration: '{configuration}'. Expected one of {CONFIGS}.")
    with _MODEL_LOCK:
        if configuration not in _MODEL_INSTANCES:
            _MODEL_INSTANCES[configuration] = FrozenAlzheimersModel(configuration=configuration, root=ROOT)
        return _MODEL_INSTANCES[configuration]


def get_architecture_label(model_name: str) -> str:
    if model_name == "hybrid":
        return "Hybrid Quantum-Classical Neural Network"
    if model_name == "classical_dnn":
        return "Classical Deep Neural Network"
    return model_name


class AlzheimersPredictionService:
    """
    Fast, inference-only prediction service sharing the frozen Alzheimer's model singleton.
    """

    def __init__(self, configuration: str):
        self.configuration = configuration
        self.frozen = get_frozen_alzheimers_model(configuration)
        self.model_name = self.frozen.model_name
        self.model_architecture = get_architecture_label(self.frozen.model_name)
        self.model_version = self.frozen.checkpoint_sha256[:12]
        self.threshold = float(self.frozen.threshold)
        self._lock = Lock()

    def predict(self, features_dict: Dict[str, Any]) -> Dict[str, Any]:
        raw_order = self.frozen.raw_features
        missing = [f for f in raw_order if f not in features_dict]
        if missing:
            raise ValueError(f"Missing required features for {self.configuration}: {missing}")

        row = {f: float(features_dict[f]) for f in raw_order}
        for k, v in row.items():
            if not np.isfinite(v):
                raise ValueError(f"Feature '{k}' must be a finite number.")

        if row["SystolicBP"] <= row["DiastolicBP"]:
            raise ValueError("SystolicBP must be strictly greater than DiastolicBP.")

        df = pd.DataFrame([row], columns=raw_order)

        start = time.perf_counter()
        with self._lock:
            prob = float(self.frozen.predict_proba(df)[0])
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        predicted_class = 1 if prob >= self.threshold else 0
        predicted_label = (
            "Dataset Class 1 (Positive)" if predicted_class == 1 else "Dataset Class 0 (Negative)"
        )

        return {
            "disease": "alzheimers",
            "configuration": self.configuration,
            "model_architecture": self.model_architecture,
            "model_version": self.model_version,
            "predicted_class": predicted_class,
            "predicted_label": predicted_label,
            "positive_probability": prob,
            "negative_probability": 1.0 - prob,
            "classification_threshold": self.threshold,
            "inference_time_ms": round(elapsed_ms, 2),
            "research_disclaimer": DISCLAIMER,
        }


_PREDICTION_SERVICES: Dict[str, AlzheimersPredictionService] = {}
_PRED_SVC_LOCK = Lock()


def get_alzheimers_prediction_service(configuration: str) -> AlzheimersPredictionService:
    if configuration not in CONFIGS:
        raise ValueError(f"Unsupported Alzheimer's configuration: '{configuration}'.")
    with _PRED_SVC_LOCK:
        if configuration not in _PREDICTION_SERVICES:
            _PREDICTION_SERVICES[configuration] = AlzheimersPredictionService(configuration)
        return _PREDICTION_SERVICES[configuration]
