import os
import sys
from pathlib import Path
from fastapi.testclient import TestClient

# Add app and backend to path
SERVICE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVICE_ROOT))

from app.main import app, INTERNAL_SERVICE_TOKEN


client = TestClient(app)
AUTH_HEADERS = {"X-Internal-Token": INTERNAL_SERVICE_TOKEN}


SAMPLE_30_RAW_FEATURES = {
    "radius1": 17.99, "texture1": 10.38, "perimeter1": 122.8, "area1": 1001.0,
    "smoothness1": 0.1184, "compactness1": 0.2776, "concavity1": 0.3001,
    "concave_points1": 0.1471, "symmetry1": 0.2419, "fractal_dimension1": 0.07871,
    "radius2": 1.095, "texture2": 0.9053, "perimeter2": 8.589, "area2": 153.4,
    "smoothness2": 0.006399, "compactness2": 0.04904, "concavity2": 0.05373,
    "concave_points2": 0.01587, "symmetry2": 0.03003, "fractal_dimension2": 0.006193,
    "radius3": 25.38, "texture3": 17.33, "perimeter3": 184.6, "area3": 2019.0,
    "smoothness3": 0.1622, "compactness3": 0.6656, "concavity3": 0.7119,
    "concave_points3": 0.2654, "symmetry3": 0.4601, "fractal_dimension3": 0.1189
}


def test_internal_health():
    res = client.get("/internal/health")
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["status"] == "healthy"
    assert "torch_version" in data
    assert "disclaimer" in data


def test_internal_models_auth_required():
    # Without internal token
    res = client.get("/internal/models")
    assert res.status_code == 401

    # With invalid token
    res_bad = client.get("/internal/models", headers={"X-Internal-Token": "bad-token"})
    assert res_bad.status_code == 401


def test_internal_models_with_token():
    res = client.get("/internal/models", headers=AUTH_HEADERS)
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["selected_slug"] == "classical-dnn"
    assert len(data["supported_models"]) >= 4


def test_predict_classical_dnn_raw_features():
    payload = {
        "disease_slug": "breast-cancer-wdbc",
        "model_slug": "classical-dnn",
        "raw_features": SAMPLE_30_RAW_FEATURES
    }
    res = client.post("/internal/predict", json=payload, headers=AUTH_HEADERS)
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["predicted_class"] in [0, 1]
    assert data["predicted_label"] in ["Benign", "Malignant"]
    assert 0.0 <= data["prediction_score"] <= 1.0
    assert data["classification_threshold"] == 0.5
    assert data["features_used"] == 30
    assert data["inference_time_ms"] > 0
    assert "disclaimer" in data


def test_predict_missing_feature_rejected():
    incomplete_features = SAMPLE_30_RAW_FEATURES.copy()
    del incomplete_features["radius1"]

    payload = {
        "disease_slug": "breast-cancer-wdbc",
        "model_slug": "classical-dnn",
        "raw_features": incomplete_features
    }
    res = client.post("/internal/predict", json=payload, headers=AUTH_HEADERS)
    assert res.status_code == 400
    assert "Missing" in res.json()["detail"]


def test_predict_preprocessed_features():
    preprocessed_dummy = [0.5] * 30
    payload = {
        "disease_slug": "breast-cancer-wdbc",
        "model_slug": "classical-dnn",
        "preprocessed_features": preprocessed_dummy
    }
    res = client.post("/internal/predict", json=payload, headers=AUTH_HEADERS)
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["features_used"] == 30


def test_predict_logistic_regression():
    payload = {
        "disease_slug": "breast-cancer-wdbc",
        "model_slug": "logistic-regression",
        "raw_features": SAMPLE_30_RAW_FEATURES
    }
    res = client.post("/internal/predict", json=payload, headers=AUTH_HEADERS)
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["framework"] == "scikit-learn"
    assert data["predicted_label"] == "Malignant"  # This is a classic malignant profile in WDBC


def test_shap_explanation():
    preprocessed_dummy = [0.5] * 30
    payload = {
        "disease_slug": "breast-cancer-wdbc",
        "model_slug": "classical-dnn",
        "features": preprocessed_dummy,
        "top_n": 5
    }
    res = client.post("/internal/explain", json=payload, headers=AUTH_HEADERS)
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert "base_value" in data
    assert len(data["top_contributing_features"]) == 5
    assert len(data["all_feature_contributions"]) == 30
    assert len(data["limitations"]) > 0


if __name__ == "__main__":
    print("Running ML Service Verification Suite...")
    test_internal_health()
    print("✓ test_internal_health passed")
    test_internal_models_auth_required()
    print("✓ test_internal_models_auth_required passed")
    test_internal_models_with_token()
    print("✓ test_internal_models_with_token passed")
    test_predict_classical_dnn_raw_features()
    print("✓ test_predict_classical_dnn_raw_features passed")
    test_predict_missing_feature_rejected()
    print("✓ test_predict_missing_feature_rejected passed")
    test_predict_preprocessed_features()
    print("✓ test_predict_preprocessed_features passed")
    test_predict_logistic_regression()
    print("✓ test_predict_logistic_regression passed")
    print("All ML-Service tests executed successfully!")
