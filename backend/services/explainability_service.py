
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd
import shap
import torch


ROOT = Path(__file__).resolve().parents[2]

import importlib.util

spec_dnn = importlib.util.spec_from_file_location(
    "baselines_classical_dnn",
    str(ROOT / "backend" / "baselines" / "classical_dnn.py")
)
mod_dnn = importlib.util.module_from_spec(spec_dnn)
spec_dnn.loader.exec_module(mod_dnn)
ClassicalDNN = mod_dnn.ClassicalDNN

spec_hybrid = importlib.util.spec_from_file_location(
    "hybrid_model_wdbc",
    str(ROOT / "backend" / "quantum_ml" / "hybrid" / "hybrid_model.py")
)
mod_hybrid = importlib.util.module_from_spec(spec_hybrid)
spec_hybrid.loader.exec_module(mod_hybrid)
HybridQuantumClassifier = mod_hybrid.HybridQuantumClassifier


class ExplainabilityService:

    def __init__(self):

        self.model_dir = (
            ROOT / "artifacts" / "final_model"
        )

        self.result_dir = (
            ROOT / "research" / "results"
            / "explainability"
        )

        self.data_dir = (
            ROOT / "datasets" / "processed"
            / "classical"
        )

        self.lock = Lock()

        manifest_path = (
            self.model_dir / "selection_manifest.json"
        )

        checkpoint_path = (
            self.model_dir / "selected_model.pth"
        )

        with open(
            manifest_path,
            encoding="utf-8"
        ) as file:
            self.manifest = json.load(file)

        digest = hashlib.sha256(
            checkpoint_path.read_bytes()
        ).hexdigest()

        if digest != self.manifest["checkpoint_sha256"]:
            raise ValueError(
                "Frozen model checksum mismatch"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        self.model_name = self.manifest["model"]

        if checkpoint["model_name"] != self.model_name:
            raise ValueError("Model metadata mismatch")

        self.features = checkpoint["feature_columns"]

        if self.model_name == "Classical DNN":

            self.model = ClassicalDNN(
                input_features=len(self.features)
            )

        elif self.model_name == "Hybrid QNN":

            self.model = HybridQuantumClassifier(
                input_features=len(self.features),
                num_qubits=4,
                quantum_layers=2
            )

        else:
            raise ValueError(
                "Unsupported selected model"
            )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        # Fixed training-only background
        train_df = pd.read_csv(
            self.data_dir / "wdbc_train.csv"
        )

        X_train = train_df[
            self.features
        ].to_numpy(dtype=np.float32)

        rng = np.random.default_rng(42)

        background_indices = rng.choice(
            len(X_train),
            size=min(12, len(X_train)),
            replace=False
        )

        background = X_train[
            background_indices
        ]

        self.explainer = shap.Explainer(
            self.predict_batch,
            shap.maskers.Independent(
                background,
                max_samples=len(background)
            ),
            algorithm="permutation",
            feature_names=self.features
        )


    def predict_batch(self, X):

        X = np.asarray(
            X,
            dtype=np.float32
        )

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.shape[1] != len(self.features):
            raise ValueError(
                "Incorrect number of features"
            )

        if not np.isfinite(X).all():
            raise ValueError(
                "Non-finite feature values"
            )

        results = []

        with torch.no_grad():

            for start in range(0, len(X), 8):

                batch = torch.from_numpy(
                    X[start:start + 8]
                )

                logits = self.model(batch)

                probabilities = torch.sigmoid(
                    logits
                )

                results.extend(
                    probabilities.numpy()
                    .reshape(-1)
                    .tolist()
                )

        return np.asarray(
            results,
            dtype=np.float64
        )


    def get_model_info(self):

        return {
            "model": self.model_name,
            "feature_count": len(self.features),
            "feature_names": self.features,
            "threshold": self.manifest[
                "classification_threshold"
            ],
            "input_format": (
                "Preprocessed and standardised "
                "30-feature WDBC vector"
            ),
            "research_only": True
        }


    def get_global_importance(self):

        path = (
            self.result_dir
            / "global_feature_importance.csv"
        )

        df = pd.read_csv(path)

        return {
            "model": self.model_name,
            "features": df.to_dict(
                orient="records"
            ),
            "source": (
                "Exploratory validation SHAP analysis"
            ),
            "research_only": True
        }


    @lru_cache(maxsize=64)
    def explain_cached(self, feature_tuple):

        X = np.asarray(
            feature_tuple,
            dtype=np.float32
        ).reshape(1, -1)

        with self.lock:

            explanation = self.explainer(
                X,
                max_evals=(
                    2 * len(self.features) + 1
                )
            )

        values = np.asarray(
            explanation.values[0],
            dtype=float
        ).reshape(-1)

        baseline = float(
            np.asarray(
                explanation.base_values
            ).reshape(-1)[0]
        )

        probability = float(
            self.predict_batch(X)[0]
        )

        contributions = [
            {
                "feature": name,
                "standardised_value": float(
                    X[0, i]
                ),
                "shap_value": float(
                    values[i]
                )
            }
            for i, name in enumerate(self.features)
        ]

        contributions.sort(
            key=lambda item: abs(
                item["shap_value"]
            ),
            reverse=True
        )

        return {
            "model": self.model_name,
            "malignant_probability": probability,
            "predicted_class": (
                "Malignant"
                if probability >= self.manifest[
                    "classification_threshold"
                ]
                else "Benign"
            ),
            "baseline_probability": baseline,
            "shap_sum": float(
                baseline + values.sum()
            ),
            "additivity_error": float(
                abs(
                    baseline
                    + values.sum()
                    - probability
                )
            ),
            "feature_contributions": contributions,
            "research_only": True
        }


    def explain_local(self, features):

        if len(features) != len(self.features):
            raise ValueError(
                "Expected exactly "
                f"{len(self.features)} features"
            )

        X = np.asarray(
            features,
            dtype=np.float32
        )

        if not np.isfinite(X).all():
            raise ValueError(
                "Features must be finite"
            )

        # Cache key matches float32 model input
        key = tuple(
            float(value)
            for value in X
        )

        return self.explain_cached(key)


@lru_cache(maxsize=1)
def get_explainability_service():
    return ExplainabilityService()
