import hashlib
import json
from pathlib import Path
import sys
from threading import Lock
from typing import Any, Dict, Optional, Tuple
import joblib
import torch


ROOT = Path(__file__).resolve().parents[4]

# Ensure project research folders are importable for model class definitions
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend" / "baselines"))
sys.path.insert(0, str(ROOT / "backend" / "quantum_ml" / "hybrid"))

from backend.baselines.classical_dnn import ClassicalDNN
from backend.quantum_ml.hybrid.hybrid_model import HybridQuantumClassifier


ARTIFACTS_DIR = ROOT / "artifacts"
FINAL_MODEL_DIR = ARTIFACTS_DIR / "final_model"
CLASSICAL_MODELS_DIR = ARTIFACTS_DIR / "classical_models"
QUANTUM_MODELS_DIR = ARTIFACTS_DIR / "quantum_models"


class ModelRegistryService:
    _instance = None
    _lock = Lock()

    def __init__(self):
        self.cached_models: Dict[str, Any] = {}
        self.cached_metadata: Dict[str, Dict[str, Any]] = {}
        self.manifest = self._load_manifest()

    @classmethod
    def get_instance(cls) -> "ModelRegistryService":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = ModelRegistryService()
        return cls._instance

    def _load_manifest(self) -> Dict[str, Any]:
        manifest_path = FINAL_MODEL_DIR / "selection_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Selection manifest not found: {manifest_path}")

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        checkpoint_path = FINAL_MODEL_DIR / manifest["checkpoint"]
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Selected checkpoint file not found: {checkpoint_path}")

        # Verify SHA256 checksum
        computed_hash = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        if computed_hash != manifest["checkpoint_sha256"]:
            raise ValueError(
                f"Checksum mismatch for selected model checkpoint: {computed_hash} != {manifest['checkpoint_sha256']}"
            )

        return manifest

    def get_model(self, model_slug: str = "classical-dnn") -> Tuple[Any, Dict[str, Any]]:
        """
        Retrieves model from cache or loads from disk checkpoint
        """
        slug = model_slug.lower()

        with self._lock:
            if slug in self.cached_models:
                return self.cached_models[slug], self.cached_metadata[slug]

            model, metadata = self._load_model_by_slug(slug)
            self.cached_models[slug] = model
            self.cached_metadata[slug] = metadata
            return model, metadata

    def _load_model_by_slug(self, slug: str) -> Tuple[Any, Dict[str, Any]]:
        if slug in ["classical-dnn", "selected-model"]:
            ckpt_path = FINAL_MODEL_DIR / "selected_model.pth"
            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            feature_cols = checkpoint.get("feature_columns", [f"feat_{i}" for i in range(30)])

            model = ClassicalDNN(input_features=len(feature_cols))
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()

            metadata = {
                "slug": "classical-dnn",
                "name": "Classical Deep Neural Network",
                "type": "classical",
                "framework": "pytorch",
                "checkpoint": "selected_model.pth",
                "checkpoint_sha256": self.manifest.get("checkpoint_sha256"),
                "threshold": self.manifest.get("classification_threshold", 0.5),
                "is_frozen": True,
                "input_features": len(feature_cols),
                "feature_columns": feature_cols,
            }
            return model, metadata

        elif slug == "hybrid-cqc":
            ckpt_path = QUANTUM_MODELS_DIR / "hybrid_cqc_best.pth"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Hybrid checkpoint not found: {ckpt_path}")

            checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model = HybridQuantumClassifier(input_features=30, num_qubits=4, quantum_layers=2)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()

            metadata = {
                "slug": "hybrid-cqc",
                "name": "Hybrid CQC Neural Network",
                "type": "hybrid",
                "framework": "pytorch",
                "checkpoint": "hybrid_cqc_best.pth",
                "threshold": 0.5,
                "is_frozen": True,
                "input_features": 30,
            }
            return model, metadata

        elif slug == "logistic-regression":
            model_path = CLASSICAL_MODELS_DIR / "logistic_regression.joblib"
            model = joblib.load(model_path)
            metadata = {
                "slug": "logistic-regression",
                "name": "Logistic Regression",
                "type": "classical",
                "framework": "scikit-learn",
                "checkpoint": "logistic_regression.joblib",
                "threshold": 0.5,
                "is_frozen": True,
                "input_features": 30,
            }
            return model, metadata

        elif slug == "svm":
            model_path = CLASSICAL_MODELS_DIR / "svm.joblib"
            model = joblib.load(model_path)
            metadata = {
                "slug": "svm",
                "name": "Support Vector Machine",
                "type": "classical",
                "framework": "scikit-learn",
                "checkpoint": "svm.joblib",
                "threshold": 0.5,
                "is_frozen": True,
                "input_features": 30,
            }
            return model, metadata

        elif slug == "random-forest":
            model_path = CLASSICAL_MODELS_DIR / "random_forest.joblib"
            model = joblib.load(model_path)
            metadata = {
                "slug": "random-forest",
                "name": "Random Forest",
                "type": "classical",
                "framework": "scikit-learn",
                "checkpoint": "random_forest.joblib",
                "threshold": 0.5,
                "is_frozen": True,
                "input_features": 30,
            }
            return model, metadata

        elif slug == "xgboost":
            model_path = CLASSICAL_MODELS_DIR / "xgboost.joblib"
            model = joblib.load(model_path)
            metadata = {
                "slug": "xgboost",
                "name": "XGBoost Classifier",
                "type": "classical",
                "framework": "xgboost",
                "checkpoint": "xgboost.joblib",
                "threshold": 0.5,
                "is_frozen": True,
                "input_features": 30,
            }
            return model, metadata

        else:
            raise ValueError(f"Model slug '{slug}' is not supported for active inference.")

    def list_available_models(self) -> Dict[str, Any]:
        return {
            "selected_model": self.manifest.get("model", "Classical DNN"),
            "selected_slug": "classical-dnn",
            "threshold": self.manifest.get("classification_threshold", 0.5),
            "supported_models": [
                {"slug": "classical-dnn", "name": "Classical Deep Neural Network", "type": "classical", "framework": "pytorch"},
                {"slug": "hybrid-cqc", "name": "Hybrid CQC Neural Network", "type": "hybrid", "framework": "pytorch"},
                {"slug": "logistic-regression", "name": "Logistic Regression", "type": "classical", "framework": "scikit-learn"},
                {"slug": "svm", "name": "Support Vector Machine", "type": "classical", "framework": "scikit-learn"},
                {"slug": "random-forest", "name": "Random Forest", "type": "classical", "framework": "scikit-learn"},
                {"slug": "xgboost", "name": "XGBoost", "type": "classical", "framework": "xgboost"},
            ]
        }


def get_model_registry() -> ModelRegistryService:
    return ModelRegistryService.get_instance()

