from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field
from app.schemas.predict import RESEARCH_DISCLAIMER


class ModelInfo(BaseModel):
    slug: str
    name: str
    model_type: str
    framework: str
    version: str
    checkpoint: str
    checkpoint_sha256: Optional[str] = None
    input_features: int
    classification_threshold: float
    is_frozen: bool = True
    metrics: Dict[str, Optional[float]]
    architecture: Dict[str, Any]


class ModelCatalogResponse(BaseModel):
    success: bool = True
    count: int
    selected_production_model: str
    models: List[ModelInfo]
    disclaimer: str = RESEARCH_DISCLAIMER


class HealthResponse(BaseModel):
    success: bool = True
    service: str = "QuantumMed-AI Python ML Inference Microservice"
    version: str = "1.0.0"
    status: str = "healthy"
    torch_device: str
    torch_version: str
    selected_model_loaded: bool
    models_cached: int
    preprocessor_loaded: bool
    disclaimer: str = RESEARCH_DISCLAIMER

