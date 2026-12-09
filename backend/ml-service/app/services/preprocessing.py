import math
from pathlib import Path
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[4]
PREPROCESSOR_DIR = ROOT / "artifacts" / "preprocessors"


class WDBCPreprocessorService:
    _instance = None

    def __init__(self):
        self.preprocessor_path = PREPROCESSOR_DIR / "wdbc_preprocessor.joblib"
        self.angle_scaler_path = PREPROCESSOR_DIR / "quantum_angle_scaler.joblib"

        if not self.preprocessor_path.exists():
            raise FileNotFoundError(f"Preprocessor artifact missing at {self.preprocessor_path}")

        data = joblib.load(self.preprocessor_path)

        if not isinstance(data, dict):
            raise TypeError("Expected preprocessor artifact to be a dictionary structure.")

        self.imputer = data["imputer"]
        self.scaler = data["scaler"]
        self.pca = data["pca"]
        self.feature_order: List[str] = data["classical_features"]
        self.quantum_features: List[str] = data["quantum_features"]
        self.target_mapping: Dict[str, int] = data["target_mapping"]

        if self.angle_scaler_path.exists():
            self.angle_scaler = joblib.load(self.angle_scaler_path)
        else:
            self.angle_scaler = None

    @classmethod
    def get_instance(cls) -> "WDBCPreprocessorService":
        if cls._instance is None:
            cls._instance = WDBCPreprocessorService()
        return cls._instance

    def validate_and_order_raw_features(self, raw_features: Dict[str, float]) -> np.ndarray:
        """
        Validates raw feature dictionary against frozen 30-feature WDBC order
        """
        missing_features = [f for f in self.feature_order if f not in raw_features]
        if missing_features:
            raise ValueError(
                f"Missing {len(missing_features)} required feature(s): {missing_features[:5]}..."
            )

        values = []
        for feature in self.feature_order:
            val = raw_features[feature]
            if val is None or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(
                    f"Feature '{feature}' has invalid or non-finite value: {val}. "
                    "Must be a real finite number."
                )
            values.append(float(val))

        # Return as 2D array (1, 30)
        return np.array([values], dtype=np.float32)

    def transform_classical(self, X_raw: np.ndarray) -> np.ndarray:
        """
        Applies frozen imputation and standard scaling. Never calls fit().
        """
        if X_raw.ndim == 1:
            X_raw = X_raw.reshape(1, -1)

        if X_raw.shape[1] != len(self.feature_order):
            raise ValueError(
                f"Expected {len(self.feature_order)} features, got {X_raw.shape[1]}"
            )

        if not np.isfinite(X_raw).all():
            raise ValueError("Feature matrix contains non-finite values (NaN or Inf).")

        X_df = pd.DataFrame(X_raw, columns=self.feature_order)
        imputed = self.imputer.transform(X_df)
        scaled = self.scaler.transform(np.asarray(imputed))
        return np.asarray(scaled, dtype=np.float32)

    def transform_quantum(self, X_scaled: np.ndarray) -> np.ndarray:
        """
        Applies PCA (30 -> 4) and min-max angle scaling for quantum circuits.
        """
        if X_scaled.ndim == 1:
            X_scaled = X_scaled.reshape(1, -1)

        pca_transformed = self.pca.transform(X_scaled)

        if self.angle_scaler is not None:
            angle_scaled = self.angle_scaler.transform(pca_transformed)
            return angle_scaled.astype(np.float32)

        return pca_transformed.astype(np.float32)


def get_preprocessor() -> WDBCPreprocessorService:
    return WDBCPreprocessorService.get_instance()

