from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field, root_validator


class CardioRawFeatures(BaseModel):
    age_years: float = Field(..., ge=18.0, le=100.0, description="Age in years (18-100)")
    height: float = Field(..., ge=120.0, le=220.0, description="Height in cm (120-220)")
    weight: float = Field(..., ge=30.0, le=200.0, description="Weight in kg (30-200)")
    ap_hi: float = Field(..., ge=70.0, le=240.0, description="Systolic blood pressure (mmHg)")
    ap_lo: float = Field(..., ge=40.0, le=160.0, description="Diastolic blood pressure (mmHg)")
    gender: int = Field(..., ge=1, le=2, description="1: Women, 2: Men")
    cholesterol: int = Field(..., ge=1, le=3, description="1: Normal, 2: Above Normal, 3: Well Above Normal")
    gluc: int = Field(..., ge=1, le=3, description="1: Normal, 2: Above Normal, 3: Well Above Normal")
    smoke: int = Field(..., ge=0, le=1, description="0: Non-smoker, 1: Smoker")
    alco: int = Field(..., ge=0, le=1, description="0: Non-drinker, 1: Drinker")
    active: int = Field(..., ge=0, le=1, description="0: Inactive, 1: Active")

    @root_validator(skip_on_failure=True)
    def check_bp(cls, values):
        ap_hi = values.get("ap_hi")
        ap_lo = values.get("ap_lo")
        if ap_hi is not None and ap_lo is not None and ap_hi <= ap_lo:
            raise ValueError(f"Systolic BP ({ap_hi}) must be strictly greater than Diastolic BP ({ap_lo})")
        return values


class CardioExplainRequest(BaseModel):
    features: CardioRawFeatures
    enable_cache: Optional[bool] = False


class FeatureContribution(BaseModel):
    feature: str
    display_name: str
    feature_value: float
    shap_value: float
    contribution_percentage_points: float
    direction: str


class CardioExplainResponse(BaseModel):
    disease: str = "cardiovascular"
    model_name: str
    model_version: str
    predicted_class: int
    predicted_label: str
    positive_probability: float
    negative_probability: float
    classification_threshold: float
    base_value: float
    total_shap_contribution: float
    reconstructed_probability: float
    additivity_error: float
    all_feature_values: Dict[str, float]
    top_positive_features: List[FeatureContribution]
    top_negative_features: List[FeatureContribution]
    feature_contributions: List[FeatureContribution]
    waterfall_steps: List[Dict[str, Any]]
    processing_time_ms: float
    cache_status: str
    research_disclaimer: str
