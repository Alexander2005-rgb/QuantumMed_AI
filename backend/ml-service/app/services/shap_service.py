from pathlib import Path
import sys
from threading import Lock
from typing import Dict, List, Any
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[4]

sys.path.insert(0, str(ROOT / "backend" / "services"))
from explainability_service import ExplainabilityService, get_explainability_service

from app.schemas.predict import ExplanationResponse, FeatureContribution, RESEARCH_DISCLAIMER
from app.services.preprocessing import get_preprocessor


class ShapExplanationService:
    _instance = None
    _lock = Lock()

    def __init__(self):
        self.internal_service = get_explainability_service()
        self.preprocessor = get_preprocessor()

    @classmethod
    def get_instance(cls) -> "ShapExplanationService":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = ShapExplanationService()
        return cls._instance

    def compute_local_explanation(self, features: List[float], top_n: int = 10) -> ExplanationResponse:
        """
        Computes SHAP feature attribution using training-derived background
        """
        arr = np.array(features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        result = self.internal_service.explain_local(arr[0])

        feature_contributions = result.get("feature_contributions", [])
        prediction_score = float(result.get("malignant_probability", 0.5))
        base_value = float(result.get("baseline_probability", 0.5))

        contributions: List[FeatureContribution] = []

        for item in feature_contributions:
            name = item["feature"]
            val = float(item.get("standardised_value", 0.0))
            shap_val = float(item.get("shap_value", 0.0))
            direction = (
                "increases_malignancy_risk"
                if shap_val > 0
                else "decreases_malignancy_risk"
            )

            contributions.append(
                FeatureContribution(
                    feature=name,
                    displayName=name.replace("1", " (Mean)").replace("2", " (SE)").replace("3", " (Worst)"),
                    value=round(val, 4),
                    shap_value=round(shap_val, 4),
                    absolute_impact=round(abs(shap_val), 4),
                    direction=direction,
                )
            )

        # Sort descending by absolute impact
        sorted_contributions = sorted(contributions, key=lambda c: c.absolute_impact, reverse=True)
        top_contributions = sorted_contributions[:top_n]

        limitations = [
            "SHAP explains model mathematical output dynamics, not biological or clinical etiology.",
            "Attribution scores reflect model reliance upon correlation patterns within the training distribution.",
            "Scientific research and benchmarking use only. Not certified for diagnostic or treatment decisions.",
        ]

        return ExplanationResponse(
            success=True,
            model_slug="classical-dnn",
            model_name=self.internal_service.model_name,
            base_value=round(base_value, 4),
            prediction_score=round(prediction_score, 4),
            all_feature_contributions=contributions,
            top_contributing_features=top_contributions,
            limitations=limitations,
            disclaimer=RESEARCH_DISCLAIMER,
        )


def get_shap_service() -> ShapExplanationService:
    return ShapExplanationService.get_instance()

