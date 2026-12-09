
import json
import sys

from pathlib import Path
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
import torch


# ========================================
# 1. CONFIGURATION
# ========================================

ROOT = Path(__file__).resolve().parents[3]

BENCHMARK_SOURCE = (
    ROOT / "backend" / "benchmarking"
    / "cardiovascular"
)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(BENCHMARK_SOURCE))

from run_repeated_experiments import (
    sha256,
    create_model
)


FINAL_DIR = (
    ROOT / "artifacts"
    / "cardiovascular" / "final_model"
)

EVALUATION_DIR = (
    ROOT / "research" / "results"
    / "cardiovascular" / "final_evaluation"
)

MANIFEST_PATH = (
    FINAL_DIR / "selection_manifest.json"
)

CHECKPOINT_PATH = (
    FINAL_DIR / "selected_model.pth"
)

RAW_FEATURES = [
    "age_years",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "gender",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active"
]

FEATURE_LABELS = {
    "age_years": "Age (years)",
    "height": "Height (cm)",
    "weight": "Weight (kg)",
    "ap_hi": "Systolic BP (mmHg)",
    "ap_lo": "Diastolic BP (mmHg)",
    "gender": "Gender (dataset code)",
    "cholesterol": "Cholesterol category",
    "gluc": "Glucose category",
    "smoke": "Smoking",
    "alco": "Alcohol consumption",
    "active": "Physical activity"
}


# ========================================
# 2. FROZEN MODEL SERVICE
# ========================================

class FrozenCardiovascularModel:

    def __init__(self):

        with MANIFEST_PATH.open(
            encoding="utf-8"
        ) as file:

            self.manifest = json.load(file)

        self.verify_integrity()

        self.model_name = self.manifest[
            "model"
        ]

        self.threshold = self.manifest[
            "classification_threshold"
        ]

        self.feature_columns = self.manifest[
            "feature_columns"
        ]

        self.preprocessor = joblib.load(

            ROOT / self.manifest["preprocessor"]
        )

        if list(
            self.preprocessor.feature_names_in_
        ) != RAW_FEATURES:

            raise ValueError(
                "Raw feature order mismatch"
            )

        if list(
            self.preprocessor.get_feature_names_out()
        ) != self.feature_columns:

            raise ValueError(
                "Encoded feature order mismatch"
            )

        checkpoint = torch.load(

            CHECKPOINT_PATH,

            map_location="cpu",

            weights_only=True
        )

        if (
            checkpoint["model_name"]
            != self.model_name
            or checkpoint["seed"]
            != self.manifest["seed"]
            or checkpoint["feature_columns"]
            != self.feature_columns
            or checkpoint["classification_threshold"]
            != self.threshold
        ):

            raise ValueError(
                "Checkpoint metadata mismatch"
            )

        self.model = create_model(

            self.model_name,

            self.manifest["seed"]
        )

        self.model.load_state_dict(

            checkpoint["model_state_dict"]
        )

        self.model.eval()

        print(
            "Frozen model loaded:",
            self.model_name
        )


    # ====================================
    # 3. VERIFY MODEL INTEGRITY
    # ====================================

    def verify_integrity(self):

        manifest = self.manifest

        if manifest["selection_status"] != "frozen":

            raise RuntimeError(
                "Model has not been frozen"
            )

        if manifest["test_set_used_at_selection"]:

            raise RuntimeError(
                "Invalid selection procedure"
            )

        if sha256(CHECKPOINT_PATH) != manifest[
            "checkpoint_sha256"
        ]:

            raise RuntimeError(
                "Checkpoint hash mismatch"
            )

        preprocessor_path = (
            ROOT / manifest["preprocessor"]
        )

        if sha256(preprocessor_path) != manifest[
            "preprocessor_sha256"
        ]:

            raise RuntimeError(
                "Preprocessor hash mismatch"
            )

        source_paths = {

            "dnn": (
                ROOT / "backend" / "ml"
                / "cardiovascular"
                / "classical_dnn.py"
            ),

            "hybrid": (
                ROOT / "backend" / "quantum_ml"
                / "cardiovascular"
                / "hybrid_model.py"
            ),

            "qnn": (
                ROOT / "backend" / "quantum_ml"
                / "cardiovascular"
                / "qnn_model.py"
            ),

            "benchmark_script": (
                BENCHMARK_SOURCE
                / "run_repeated_experiments.py"
            )
        }

        for name, path in source_paths.items():

            if sha256(path) != manifest[
                "source_hashes"
            ][name]:

                raise RuntimeError(
                    f"Source file changed: {name}"
                )

        for package, expected in manifest[
            "versions"
        ].items():

            if version(package) != expected:

                raise RuntimeError(
                    f"Dependency version changed: "
                    f"{package}"
                )

        with open(

            EVALUATION_DIR
            / "evaluation_completed.json",

            encoding="utf-8"

        ) as file:

            evaluation = json.load(file)

        if (
            evaluation["status"] != "completed"
            or evaluation["manifest_sha256"]
            != sha256(MANIFEST_PATH)
            or evaluation["checkpoint_sha256"]
            != manifest["checkpoint_sha256"]
        ):

            raise RuntimeError(
                "Final evaluation integrity failed"
            )


    # ====================================
    # 4. PREDICT ENCODED FEATURES
    # ====================================

    def predict_processed(self, X):

        X = np.asarray(
            X,
            dtype=np.float32
        )

        if (
            X.ndim != 2
            or X.shape[1] != 16
        ):

            raise ValueError(
                "Expected 16 encoded features"
            )

        if not np.isfinite(X).all():

            raise ValueError(
                "Invalid processed features"
            )

        tensor = torch.from_numpy(X)

        predictions = []

        self.model.eval()

        with torch.no_grad():

            for batch in tensor.split(128):

                logits = self.model(batch)

                probabilities = torch.sigmoid(
                    logits
                )

                predictions.append(
                    probabilities.cpu().numpy()
                )

        return np.concatenate(
            predictions
        ).astype(float)


    # ====================================
    # 5. PREDICT ORIGINAL FEATURES
    # ====================================

    def predict_proba(self, X):

        if isinstance(X, pd.DataFrame):

            df = X.loc[:, RAW_FEATURES].copy()

        else:

            X = np.asarray(
                X,
                dtype=float
            )

            if (
                X.ndim != 2
                or X.shape[1] != 11
            ):

                raise ValueError(
                    "Expected 11 original features"
                )

            df = pd.DataFrame(

                X,

                columns=RAW_FEATURES
            )

        if np.isinf(
            df.to_numpy(dtype=float)
        ).any():

            raise ValueError(
                "Infinite input values detected"
            )

        # Reuse fitted preprocessing.
        # Never fit or retrain here.
        processed = self.preprocessor.transform(df)

        return self.predict_processed(
            processed
        )


if __name__ == "__main__":

    model = FrozenCardiovascularModel()

    print("Model:", model.model_name)

    print("Threshold:", model.threshold)

    print("Raw features:", RAW_FEATURES)

    print("Frozen model verification passed.")
