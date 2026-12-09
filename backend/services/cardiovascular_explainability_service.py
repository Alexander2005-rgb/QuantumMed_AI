import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shap
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend" / "ml" / "cardiovascular"))
sys.path.insert(0, str(ROOT / "backend" / "quantum_ml" / "cardiovascular"))
sys.path.insert(0, str(ROOT / "backend" / "benchmarking" / "cardiovascular"))
sys.path.insert(0, str(ROOT / "backend" / "explainability" / "cardiovascular"))

from frozen_model import (
    FrozenCardiovascularModel,
    RAW_FEATURES,
    FEATURE_LABELS,
)

RESULT_DIR = ROOT / "research" / "results" / "cardiovascular" / "explainability"
BACKGROUND_PATH = RESULT_DIR / "shap_background.csv"
GLOBAL_IMPORTANCE_PATH = RESULT_DIR / "global_feature_importance.csv"
METADATA_PATH = RESULT_DIR / "explanation_metadata.json"
EXPLANATIONS_JSON_PATH = RESULT_DIR / "shap_explanations.json"

MAX_EVALS = 5 * (2 * len(RAW_FEATURES) + 1)  # 115
SEED = 42

RESEARCH_DISCLAIMER = (
    "Research platform only; not certified for clinical diagnosis. "
    "SHAP attributions describe model feature weighting, not biological causation."
)


class BoundedLRUCache:
    """Thread-safe bounded in-memory LRU cache with TTL (disabled by default)"""
    def __init__(self, capacity: int = 128, ttl_seconds: float = 300.0, enabled: bool = False):
        self.capacity = capacity
        self.ttl = ttl_seconds
        self.enabled = enabled
        self._cache: OrderedDict[str, Tuple[float, Any]] = OrderedDict()
        self._lock = Lock()

    def get(self, key: str) -> Optional[Any]:
        if not self.enabled:
            return None
        with self._lock:
            if key not in self._cache:
                return None
            ts, val = self._cache[key]
            if time.time() - ts > self.ttl:
                del self._cache[key]
                return None
            self._cache.move_to_end(key)
            return val

    def set(self, key: str, val: Any) -> None:
        if not self.enabled:
            return
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = (time.time(), val)
            if len(self._cache) > self.capacity:
                self._cache.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


class CardiovascularExplainabilityService:
    """
    Singleton thread-safe service wrapping FrozenCardiovascularModel and
    shap.PermutationExplainer for cardiovascular disease risk explainability.
    """

    def __init__(self, enable_cache: bool = False):
        self.lock = Lock()
        self.model = FrozenCardiovascularModel()
        self.model_name = self.model.model_name
        self.version = self.model.manifest.get("version", "1.0.0")
        self.threshold = self.model.threshold
        self.cache = BoundedLRUCache(capacity=128, ttl_seconds=300.0, enabled=enable_cache)

        if not BACKGROUND_PATH.exists():
            raise FileNotFoundError(f"Background dataset not found at {BACKGROUND_PATH}")

        self.background_df = pd.read_csv(BACKGROUND_PATH)[RAW_FEATURES]

        # Initialize SHAP Masker & PermutationExplainer
        self.masker = shap.maskers.Independent(
            self.background_df,
            max_samples=len(self.background_df)
        )
        self.explainer = shap.PermutationExplainer(
            self.model.predict_proba,
            self.masker,
            feature_names=RAW_FEATURES,
            seed=SEED
        )

        # Precompute base value using background data
        bg_preds = self.model.predict_proba(self.background_df)
        self.base_value = float(np.mean(bg_preds))

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "disease": "cardiovascular",
            "model_type": self.model_name,
            "model_name": "Hybrid Quantum-Classical Neural Network",
            "model_version": self.version,
            "architecture": "Hybrid Classical-Quantum-Classical (PennyLane + PyTorch)",
            "seed": self.model.manifest.get("seed", 22),
            "classification_threshold": self.threshold,
            "checkpoint_sha256": self.model.manifest.get("checkpoint_sha256"),
            "preprocessor_sha256": self.model.manifest.get("preprocessor_sha256"),
            "features_required": RAW_FEATURES,
            "feature_labels": FEATURE_LABELS,
            "background_samples": len(self.background_df),
            "explainer": "PermutationExplainer",
            "mask_eval_budget": MAX_EVALS,
            "cache_enabled": self.cache.enabled,
            "research_disclaimer": RESEARCH_DISCLAIMER,
        }

    def get_features(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": feature,
                "label": FEATURE_LABELS[feature],
                "type": "numeric" if feature in ["age_years", "height", "weight", "ap_hi", "ap_lo"] else (
                    "categorical" if feature in ["gender", "cholesterol", "gluc"] else "binary"
                ),
                "constraints": {
                    "age_years": {"min": 18, "max": 100, "unit": "years"},
                    "height": {"min": 120, "max": 220, "unit": "cm"},
                    "weight": {"min": 30, "max": 200, "unit": "kg"},
                    "ap_hi": {"min": 70, "max": 240, "unit": "mmHg"},
                    "ap_lo": {"min": 40, "max": 160, "unit": "mmHg"},
                    "gender": {"categories": [1, 2], "description": "1: Female, 2: Male"},
                    "cholesterol": {"categories": [1, 2, 3], "description": "1: Normal, 2: Above Normal, 3: Well Above"},
                    "gluc": {"categories": [1, 2, 3], "description": "1: Normal, 2: Above Normal, 3: Well Above"},
                    "smoke": {"categories": [0, 1], "description": "0: No, 1: Yes"},
                    "alco": {"categories": [0, 1], "description": "0: No, 1: Yes"},
                    "active": {"categories": [0, 1], "description": "0: No, 1: Yes"},
                }.get(feature, {})
            }
            for feature in RAW_FEATURES
        ]

    def get_global_importance(self) -> Dict[str, Any]:
        if not GLOBAL_IMPORTANCE_PATH.exists():
            raise FileNotFoundError("Global feature importance artifact not found")

        df = pd.read_csv(GLOBAL_IMPORTANCE_PATH)
        return {
            "disease": "cardiovascular",
            "model": self.model_name,
            "model_version": self.version,
            "method": "SHAP Permutation (16 background samples)",
            "validation_sample_size": 32,
            "nature": "exploratory_validation_cohort",
            "features": df.to_dict(orient="records"),
            "research_disclaimer": RESEARCH_DISCLAIMER,
        }

    def get_precomputed_explanations(self) -> Dict[str, Any]:
        if not EXPLANATIONS_JSON_PATH.exists():
            raise FileNotFoundError("Precomputed explanations JSON not found")

        with open(EXPLANATIONS_JSON_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    def explain_local(self, features_dict: Dict[str, float]) -> Dict[str, Any]:
        """
        Explain a single patient instance.
        Validates all 11 raw features and executes PermutationExplainer.
        """
        start_time = time.perf_counter()

        # Validate input features
        missing = [f for f in RAW_FEATURES if f not in features_dict]
        if missing:
            raise ValueError(f"Missing required cardiovascular features: {missing}")

        for k, v in features_dict.items():
            if not math.isfinite(v):
                raise ValueError(f"Feature '{k}' must be a finite number, received {v}")

        if features_dict["ap_hi"] <= features_dict["ap_lo"]:
            raise ValueError(
                f"Systolic blood pressure (ap_hi={features_dict['ap_hi']}) must be strictly greater "
                f"than diastolic blood pressure (ap_lo={features_dict['ap_lo']})."
            )

        # Check Cache
        cache_key = json.dumps({k: round(float(features_dict[k]), 4) for k in sorted(RAW_FEATURES)})
        cached = self.cache.get(cache_key)
        if cached is not None:
            cached_res = dict(cached)
            cached_res["cache_status"] = "HIT"
            cached_res["processing_time_ms"] = round((time.perf_counter() - start_time) * 1000.0, 2)
            return cached_res

        row_df = pd.DataFrame([{f: float(features_dict[f]) for f in RAW_FEATURES}])

        with self.lock:
            # Model prediction
            prob = float(self.model.predict_proba(row_df)[0])

            # Run SHAP explainer
            explanation = self.explainer(
                row_df,
                max_evals=MAX_EVALS,
                silent=True
            )

        shap_values = explanation.values[0]
        base = float(explanation.base_values[0]) if hasattr(explanation, "base_values") else self.base_value

        feature_contributions = []
        for j, feature in enumerate(RAW_FEATURES):
            val = float(shap_values[j])
            raw_val = float(row_df.iloc[0][feature])
            feature_contributions.append({
                "feature": feature,
                "display_name": FEATURE_LABELS[feature],
                "feature_value": raw_val,
                "shap_value": val,
                "contribution_percentage_points": val * 100.0,
                "direction": (
                    "increases_probability" if val > 0
                    else "decreases_probability" if val < 0
                    else "neutral"
                )
            })

        feature_contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
        total_shap = float(np.sum(shap_values))
        reconstructed = base + total_shap
        additivity_error = abs(prob - reconstructed)

        predicted_class = 1 if prob >= self.threshold else 0
        positive_prob = prob
        negative_prob = 1.0 - prob

        # Build waterfall breakdown
        waterfall_steps = []
        running_value = base
        for item in sorted(feature_contributions, key=lambda x: abs(x["shap_value"]), reverse=True):
            prev_value = running_value
            running_value += item["shap_value"]
            waterfall_steps.append({
                "feature": item["feature"],
                "display_name": item["display_name"],
                "feature_value": item["feature_value"],
                "shap_value": item["shap_value"],
                "contribution_points": item["contribution_percentage_points"],
                "start_value": prev_value,
                "end_value": running_value,
                "direction": item["direction"]
            })

        processing_time_ms = (time.perf_counter() - start_time) * 1000.0

        result = {
            "disease": "cardiovascular",
            "model_name": self.model_name,
            "model_version": self.version,
            "predicted_class": predicted_class,
            "predicted_label": "High Cardiovascular Risk" if predicted_class == 1 else "Low Cardiovascular Risk",
            "positive_probability": positive_prob,
            "negative_probability": negative_prob,
            "classification_threshold": self.threshold,
            "base_value": base,
            "total_shap_contribution": total_shap,
            "reconstructed_probability": reconstructed,
            "additivity_error": additivity_error,
            "all_feature_values": {f: float(features_dict[f]) for f in RAW_FEATURES},
            "top_positive_features": [f for f in feature_contributions if f["shap_value"] > 0][:3],
            "top_negative_features": [f for f in feature_contributions if f["shap_value"] < 0][:3],
            "feature_contributions": feature_contributions,
            "waterfall_steps": waterfall_steps,
            "processing_time_ms": round(processing_time_ms, 2),
            "cache_status": "MISS",
            "research_disclaimer": RESEARCH_DISCLAIMER,
        }

        self.cache.set(cache_key, result)
        return result


_instance = None
_instance_lock = Lock()


def get_cardiovascular_explainability_service(enable_cache: bool = False) -> CardiovascularExplainabilityService:
    global _instance
    if _instance is None:
        with _instance_lock:
            if _instance is None:
                _instance = CardiovascularExplainabilityService(enable_cache=enable_cache)
    if enable_cache:
        _instance.cache.enabled = True
    return _instance
