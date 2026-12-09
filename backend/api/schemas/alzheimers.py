from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, model_validator


ConfigName = Literal["full_assessment", "reduced_screening"]


class AlzheimersReducedFeatures(BaseModel):
    """22 original features for reduced_screening configuration."""
    model_config = ConfigDict(extra="forbid")

    Age: float = Field(..., ge=60.0, le=90.0, allow_inf_nan=False, description="Age in years (60-90)")
    Gender: int = Field(..., ge=0, le=1, description="0: Male, 1: Female")
    Ethnicity: int = Field(..., ge=0, le=3, description="0: Caucasian, 1: African American, 2: Asian, 3: Other")
    EducationLevel: int = Field(..., ge=0, le=3, description="0: None, 1: High School, 2: Bachelor's, 3: Higher")
    BMI: float = Field(..., ge=15.0, le=40.0, allow_inf_nan=False, description="Body Mass Index (15-40 kg/m²)")
    Smoking: int = Field(..., ge=0, le=1, description="0: No, 1: Yes")
    AlcoholConsumption: float = Field(..., ge=0.0, le=20.0, allow_inf_nan=False, description="Weekly alcohol consumption (0-20 units)")
    PhysicalActivity: float = Field(..., ge=0.0, le=10.0, allow_inf_nan=False, description="Weekly physical activity (0-10 hours)")
    DietQuality: float = Field(..., ge=0.0, le=10.0, allow_inf_nan=False, description="Diet quality score (0-10)")
    SleepQuality: float = Field(..., ge=4.0, le=10.0, allow_inf_nan=False, description="Sleep quality score (4-10)")
    FamilyHistoryAlzheimers: int = Field(..., ge=0, le=1, description="0: No, 1: Yes")
    CardiovascularDisease: int = Field(..., ge=0, le=1, description="0: No, 1: Yes")
    Diabetes: int = Field(..., ge=0, le=1, description="0: No, 1: Yes")
    Depression: int = Field(..., ge=0, le=1, description="0: No, 1: Yes")
    HeadInjury: int = Field(..., ge=0, le=1, description="0: No, 1: Yes")
    Hypertension: int = Field(..., ge=0, le=1, description="0: No, 1: Yes")
    SystolicBP: float = Field(..., ge=90.0, le=180.0, allow_inf_nan=False, description="Systolic BP (90-180 mmHg)")
    DiastolicBP: float = Field(..., ge=60.0, le=120.0, allow_inf_nan=False, description="Diastolic BP (60-120 mmHg)")
    CholesterolTotal: float = Field(..., ge=150.0, le=300.0, allow_inf_nan=False, description="Total Cholesterol (150-300 mg/dL)")
    CholesterolLDL: float = Field(..., ge=50.0, le=200.0, allow_inf_nan=False, description="LDL Cholesterol (50-200 mg/dL)")
    CholesterolHDL: float = Field(..., ge=20.0, le=100.0, allow_inf_nan=False, description="HDL Cholesterol (20-100 mg/dL)")
    CholesterolTriglycerides: float = Field(..., ge=50.0, le=400.0, allow_inf_nan=False, description="Triglycerides (50-400 mg/dL)")

    @model_validator(mode="after")
    def validate_blood_pressure(self) -> "AlzheimersReducedFeatures":
        if self.SystolicBP <= self.DiastolicBP:
            raise ValueError("SystolicBP must be strictly greater than DiastolicBP.")
        return self


class AlzheimersFullFeatures(AlzheimersReducedFeatures):
    """32 original features for full_assessment configuration."""
    model_config = ConfigDict(extra="forbid")

    MMSE: float = Field(..., ge=0.0, le=30.0, allow_inf_nan=False, description="Mini-Mental State Examination score (0-30)")
    FunctionalAssessment: float = Field(..., ge=0.0, le=10.0, allow_inf_nan=False, description="Functional assessment score (0-10)")
    MemoryComplaints: int = Field(..., ge=0, le=1, description="0: No, 1: Yes")
    BehavioralProblems: int = Field(..., ge=0, le=1, description="0: No, 1: Yes")
    ADL: float = Field(..., ge=0.0, le=10.0, allow_inf_nan=False, description="Activities of Daily Living score (0-10)")
    Confusion: int = Field(..., ge=0, le=1, description="0: No, 1: Yes")
    Disorientation: int = Field(..., ge=0, le=1, description="0: No, 1: Yes")
    PersonalityChanges: int = Field(..., ge=0, le=1, description="0: No, 1: Yes")
    DifficultyCompletingTasks: int = Field(..., ge=0, le=1, description="0: No, 1: Yes")
    Forgetfulness: int = Field(..., ge=0, le=1, description="0: No, 1: Yes")


class AlzheimersPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    configuration: ConfigName = Field("full_assessment", description="Model feature configuration")
    features: Dict[str, Any] = Field(..., description="Feature dictionary matching the selected configuration")
    consent_to_store: bool = Field(False, description="Explicit consent for optional history storage")

    @model_validator(mode="after")
    def validate_configuration_features(self) -> "AlzheimersPredictRequest":
        if self.configuration == "full_assessment":
            validated = AlzheimersFullFeatures(**self.features)
        else:
            validated = AlzheimersReducedFeatures(**self.features)
        self.features = validated.model_dump()
        return self


class AlzheimersExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    configuration: ConfigName = Field("full_assessment", description="Model feature configuration")
    features: Dict[str, Any] = Field(..., description="Feature dictionary matching the selected configuration")
    enable_cache: bool = Field(False, description="Optional synthetic-input LRU cache (disabled by default)")

    @model_validator(mode="after")
    def validate_configuration_features(self) -> "AlzheimersExplainRequest":
        if self.configuration == "full_assessment":
            validated = AlzheimersFullFeatures(**self.features)
        else:
            validated = AlzheimersReducedFeatures(**self.features)
        self.features = validated.model_dump()
        return self


class AlzheimersFeatureContribution(BaseModel):
    feature: str
    display_name: str
    feature_value: float
    shap_value: float
    contribution_percentage_points: float
    direction: str


class AlzheimersExplainResponse(BaseModel):
    disease: str = "alzheimers"
    configuration: ConfigName
    model_architecture: str
    model_version: str
    predicted_class: int
    predicted_label: str
    positive_probability: float
    negative_probability: float
    classification_threshold: float
    baseline_probability: float
    total_shap_contribution: float
    reconstructed_probability: float
    additivity_error: float
    top_positive_contributors: List[AlzheimersFeatureContribution]
    top_negative_contributors: List[AlzheimersFeatureContribution]
    feature_contributions: List[AlzheimersFeatureContribution]
    waterfall_coordinates: List[Dict[str, Any]]
    processing_time_ms: float
    cache_status: str
    research_disclaimer: str


class AlzheimersPredictResponse(BaseModel):
    disease: str = "alzheimers"
    configuration: ConfigName
    model_architecture: str
    model_version: str
    predicted_class: int
    predicted_label: str
    positive_probability: float
    negative_probability: float
    classification_threshold: float
    inference_time_ms: float
    research_disclaimer: str
