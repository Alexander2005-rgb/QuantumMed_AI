import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path
from threading import Lock, Semaphore
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.explainability.alzheimers.explain_final_model import display_name
from backend.explainability.alzheimers.frozen_model import CONFIGS, DISCLAIMER
from backend.ml.alzheimers.inspect_dataset import CATEGORY_CODES, NUMERIC_RANGES
from backend.services.alzheimers_prediction_service import (
    get_architecture_label,
    get_frozen_alzheimers_model,
)

RESULT_ROOT = ROOT / "research" / "results" / "alzheimers" / "explainability"
SEED = 42
PERMUTATIONS = 3
TOLERANCE = 1e-4


class ServiceBusyError(RuntimeError):
    """Raised when concurrent SHAP computation capacity is saturated."""


class BoundedLRUCache:
    """Thread-safe bounded LRU cache (max 64 entries per configuration, 300s TTL, disabled by default)."""

    def __init__(self, capacity: int = 64, ttl_seconds: float = 300.0, enabled: bool = False):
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


FEATURE_GROUPS: Dict[str, str] = {
    "Age": "demographic",
    "Gender": "demographic",
    "Ethnicity": "demographic",
    "EducationLevel": "demographic",
    "BMI": "lifestyle",
    "Smoking": "lifestyle",
    "AlcoholConsumption": "lifestyle",
    "PhysicalActivity": "lifestyle",
    "DietQuality": "lifestyle",
    "SleepQuality": "lifestyle",
    "FamilyHistoryAlzheimers": "medical_history",
    "CardiovascularDisease": "medical_history",
    "Diabetes": "medical_history",
    "Depression": "medical_history",
    "HeadInjury": "medical_history",
    "Hypertension": "medical_history",
    "SystolicBP": "blood_pressure",
    "DiastolicBP": "blood_pressure",
    "CholesterolTotal": "cholesterol",
    "CholesterolLDL": "cholesterol",
    "CholesterolHDL": "cholesterol",
    "CholesterolTriglycerides": "cholesterol",
    "MMSE": "cognitive",
    "FunctionalAssessment": "functional",
    "ADL": "functional",
    "MemoryComplaints": "behavioural_symptoms",
    "BehavioralProblems": "behavioural_symptoms",
    "Confusion": "behavioural_symptoms",
    "Disorientation": "behavioural_symptoms",
    "PersonalityChanges": "behavioural_symptoms",
    "DifficultyCompletingTasks": "behavioural_symptoms",
    "Forgetfulness": "behavioural_symptoms",
}

FEATURE_UNITS: Dict[str, str] = {
    "Age": "years",
    "BMI": "kg/m²",
    "AlcoholConsumption": "units/week",
    "PhysicalActivity": "hrs/week",
    "DietQuality": "score (0-10)",
    "SleepQuality": "score (4-10)",
    "SystolicBP": "mmHg",
    "DiastolicBP": "mmHg",
    "CholesterolTotal": "mg/dL",
    "CholesterolLDL": "mg/dL",
    "CholesterolHDL": "mg/dL",
    "CholesterolTriglycerides": "mg/dL",
    "MMSE": "score (0-30)",
    "FunctionalAssessment": "score (0-10)",
    "ADL": "score (0-10)",
}


class AlzheimersExplainabilityService:
    """Thread-safe SHAP PermutationExplainer service for a specific Alzheimer's configuration."""

    def __init__(self, configuration: str, enable_cache: bool = False):
        if configuration not in CONFIGS:
            raise ValueError(f"Unknown configuration: {configuration}")

        self.configuration = configuration
        self.frozen = get_frozen_alzheimers_model(configuration)
        self.model_name = self.frozen.model_name
        self.model_architecture = get_architecture_label(self.frozen.model_name)
        self.model_version = self.frozen.checkpoint_sha256[:12]
        self.threshold = float(self.frozen.threshold)
        self.raw_features = list(self.frozen.raw_features)
        self.max_evals = PERMUTATIONS * (2 * len(self.raw_features) + 1)

        self.result_dir = RESULT_ROOT / configuration
        bg_path = self.result_dir / "shap_background.csv"
        if not bg_path.exists():
            raise FileNotFoundError(f"SHAP background records missing for {configuration}")

        self.background_df = pd.read_csv(bg_path)[self.raw_features]
        self.masker = shap.maskers.Independent(self.background_df, max_samples=len(self.background_df))
        self.explainer = shap.PermutationExplainer(
            self.frozen.predict_proba,
            self.masker,
            feature_names=self.raw_features,
            seed=SEED,
        )
        self.baseline_probability = float(np.mean(self.frozen.predict_proba(self.background_df)))
        self.cache = BoundedLRUCache(capacity=64, ttl_seconds=300.0, enabled=enable_cache)
        self._lock = Lock()
        self._concurrency_gate = Semaphore(4)

    def get_model_info(self) -> Dict[str, Any]:
        meta_path = self.result_dir / "explanation_metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        return {
            "disease": "alzheimers",
            "configuration": self.configuration,
            "model_name": self.model_name,
            "model_architecture": self.model_architecture,
            "model_version": self.model_version,
            "seed": self.frozen.manifest.get("seed"),
            "classification_threshold": self.threshold,
            "raw_feature_count": len(self.raw_features),
            "encoded_feature_count": len(self.frozen.feature_columns),
            "checkpoint_sha256": self.frozen.checkpoint_sha256,
            "preprocessor_sha256": self.frozen.manifest.get("preprocessor_sha256"),
            "explainer": "PermutationExplainer",
            "background_samples": len(self.background_df),
            "mask_eval_budget": meta.get("max_evals", self.max_evals),
            "additivity_tolerance": TOLERANCE,
            "cache_enabled": self.cache.enabled,
            "cache_capacity": self.cache.capacity,
            "cache_ttl_seconds": self.cache.ttl,
            "research_disclaimer": DISCLAIMER,
        }

    def get_features(self) -> List[Dict[str, Any]]:
        specs: List[Dict[str, Any]] = []
        for feat in self.raw_features:
            if feat in NUMERIC_RANGES:
                low, high = NUMERIC_RANGES[feat]
                ftype = "numeric"
                constraints: Dict[str, Any] = {"min": low, "max": high}
            elif feat in CATEGORY_CODES:
                codes = CATEGORY_CODES[feat]
                ftype = "binary" if codes == [0, 1] else "categorical"
                constraints = {"allowed_values": codes}
            else:
                ftype = "numeric"
                constraints = {}
            specs.append({
                "name": feat,
                "display_name": display_name(feat),
                "group": FEATURE_GROUPS.get(feat, "other"),
                "type": ftype,
                "unit": FEATURE_UNITS.get(feat),
                "constraints": constraints,
            })
        return specs

    def get_global_importance(self) -> Dict[str, Any]:
        global_csv = self.result_dir / "global_feature_importance.csv"
        if not global_csv.exists():
            raise FileNotFoundError(f"Global importance artifact missing for {self.configuration}")
        df = pd.read_csv(global_csv)
        return {
            "disease": "alzheimers",
            "configuration": self.configuration,
            "model_architecture": self.model_architecture,
            "model_version": self.model_version,
            "explanation_method": "SHAP Permutation (16 training background records)",
            "validation_sample_size": 32,
            "exploratory_only": True,
            "features": df.to_dict(orient="records"),
            "research_disclaimer": DISCLAIMER,
        }

    def explain_local(self, features_dict: Dict[str, Any], enable_cache: bool = False) -> Dict[str, Any]:
        start = time.perf_counter()
        if not self._concurrency_gate.acquire(blocking=False):
            raise ServiceBusyError("Explainability service is currently busy; please retry shortly.")

        try:
            missing = [f for f in self.raw_features if f not in features_dict]
            if missing:
                raise ValueError(f"Missing required features: {missing}")

            row = {f: float(features_dict[f]) for f in self.raw_features}
            for k, v in row.items():
                if not math.isfinite(v):
                    raise ValueError(f"Feature '{k}' must be finite.")
            if row["SystolicBP"] <= row["DiastolicBP"]:
                raise ValueError("SystolicBP must be strictly greater than DiastolicBP.")

            cache_key = json.dumps({k: round(row[k], 6) for k in self.raw_features})
            if enable_cache and self.cache.enabled:
                cached = self.cache.get(cache_key)
                if cached is not None:
                    res = dict(cached)
                    res["cache_status"] = "HIT"
                    res["processing_time_ms"] = round((time.perf_counter() - start) * 1000.0, 2)
                    return res

            df = pd.DataFrame([row], columns=self.raw_features)

            with self._lock:
                prob = float(self.frozen.predict_proba(df)[0])
                explanation = self.explainer(df, max_evals=self.max_evals, silent=True)

            shap_vals = np.asarray(explanation.values[0], dtype=float)
            base = float(np.asarray(explanation.base_values).reshape(-1)[0])

            contributions: List[Dict[str, Any]] = []
            for feat, sval in zip(self.raw_features, shap_vals):
                sval_f = float(sval)
                contributions.append({
                    "feature": feat,
                    "display_name": display_name(feat),
                    "feature_value": row[feat],
                    "shap_value": sval_f,
                    "contribution_percentage_points": sval_f * 100.0,
                    "direction": "positive" if sval_f > 0 else "negative" if sval_f < 0 else "neutral",
                })

            contributions.sort(key=lambda item: -abs(item["shap_value"]))
            total_shap = float(np.sum(shap_vals))
            reconstructed = base + total_shap
            additivity_error = abs(prob - reconstructed)
            if additivity_error > TOLERANCE:
                raise RuntimeError(f"SHAP additivity check exceeded tolerance ({additivity_error:.6f} > {TOLERANCE}).")

            waterfall: List[Dict[str, Any]] = []
            running = base
            for item in contributions:
                prev = running
                running += item["shap_value"]
                waterfall.append({
                    "feature": item["feature"],
                    "display_name": item["display_name"],
                    "feature_value": item["feature_value"],
                    "shap_value": item["shap_value"],
                    "contribution_percentage_points": item["contribution_percentage_points"],
                    "start_value": prev,
                    "end_value": running,
                    "direction": item["direction"],
                })

            predicted_class = 1 if prob >= self.threshold else 0
            predicted_label = (
                "Dataset Class 1 (Positive)" if predicted_class == 1 else "Dataset Class 0 (Negative)"
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            result = {
                "disease": "alzheimers",
                "configuration": self.configuration,
                "model_architecture": self.model_architecture,
                "model_version": self.model_version,
                "predicted_class": predicted_class,
                "predicted_label": predicted_label,
                "positive_probability": prob,
                "negative_probability": 1.0 - prob,
                "classification_threshold": self.threshold,
                "baseline_probability": base,
                "total_shap_contribution": total_shap,
                "reconstructed_probability": reconstructed,
                "additivity_error": additivity_error,
                "top_positive_contributors": [c for c in contributions if c["shap_value"] > 0][:5],
                "top_negative_contributors": [c for c in contributions if c["shap_value"] < 0][:5],
                "feature_contributions": contributions,
                "waterfall_coordinates": waterfall,
                "processing_time_ms": round(elapsed_ms, 2),
                "cache_status": "MISS",
                "research_disclaimer": DISCLAIMER,
            }

            if enable_cache and self.cache.enabled:
                self.cache.set(cache_key, result)
            return result
        finally:
            self._concurrency_gate.release()


_EXPLAIN_SERVICES: Dict[str, AlzheimersExplainabilityService] = {}
_EXPLAIN_LOCK = Lock()


def get_alzheimers_explainability_service(
    configuration: str, enable_cache: bool = False
) -> AlzheimersExplainabilityService:
    if configuration not in CONFIGS:
        raise ValueError(f"Unsupported configuration: '{configuration}'.")
    with _EXPLAIN_LOCK:
        if configuration not in _EXPLAIN_SERVICES:
            _EXPLAIN_SERVICES[configuration] = AlzheimersExplainabilityService(
                configuration=configuration,
                enable_cache=enable_cache,
            )
        elif enable_cache:
            _EXPLAIN_SERVICES[configuration].cache.enabled = True
        return _EXPLAIN_SERVICES[configuration]
