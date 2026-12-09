from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field, model_validator


RESEARCH_DISCLAIMER = (
    "QuantumMed AI is an academic machine-learning research platform, not an "
    "approved clinical diagnostic system. All predictions, confidence metrics, "
    "and explainability representations are intended strictly for scientific research, "
    "benchmarking, and educational evaluation."
)


class PredictionRequest(BaseModel):
    disease_slug: str = Field(
        default="breast-cancer-wdbc",
        description="Target disease module identifier"
    )
    model_slug: str = Field(
        default="classical-dnn",
        description="Frozen model identifier (e.g. classical-dnn, hybrid-cqc, logistic-regression)"
    )
    raw_features: Optional[Dict[str, float]] = Field(
        default=None,
        description="Dictionary of raw clinical/morphometric input features mapped by feature name"
    )
    features: Optional[Dict[str, float]] = Field(
        default=None,
        description="Alias for raw_features"
    )
    preprocessed_features: Optional[List[float]] = Field(
        default=None,
        description="Pre-scaled numerical feature array (30 elements for WDBC)"
    )

    @model_validator(mode="after")
    def validate_inputs(self):
        if not self.raw_features and self.features:
            self.raw_features = self.features
        if not self.raw_features and not self.preprocessed_features:
            raise ValueError("Either raw_features (dict) or preprocessed_features (list) must be provided.")
        return self


class PredictionResponse(BaseModel):
    success: bool = True
    predicted_class: int = Field(description="Binary class output: 0 for Benign, 1 for Malignant")
    predicted_label: str = Field(description="Human-readable classification outcome ('Benign' or 'Malignant')")
    prediction_score: float = Field(description="Malignancy probability score between 0.0 and 1.0")
    classification_threshold: float = Field(default=0.5, description="Decision threshold applied")
    disease_slug: str
    model_slug: str
    model_name: str
    model_type: str
    framework: str
    features_used: int
    inference_time_ms: float
    disclaimer: str = RESEARCH_DISCLAIMER


class ExplanationRequest(BaseModel):
    disease_slug: str = Field(default="breast-cancer-wdbc")
    model_slug: str = Field(default="classical-dnn")
    features: Optional[Any] = Field(
        default=None,
        description="Preprocessed 30 feature array or raw clinical dictionary"
    )
    raw_features: Optional[Dict[str, float]] = Field(
        default=None,
        description="Raw feature dictionary mapped by feature name"
    )
    top_n: int = Field(default=10, ge=1, le=30)


class FeatureContribution(BaseModel):
    feature: str
    displayName: str
    value: float
    shap_value: float
    absolute_impact: float
    direction: str  # "increases_malignancy_risk" or "decreases_malignancy_risk"


class ExplanationResponse(BaseModel):
    success: bool = True
    model_slug: str
    model_name: str
    base_value: float = Field(description="Expected background model output prior to observing individual features")
    prediction_score: float = Field(description="Model prediction output for this instance")
    all_feature_contributions: List[FeatureContribution]
    top_contributing_features: List[FeatureContribution]
    limitations: List[str]
    disclaimer: str = RESEARCH_DISCLAIMER

