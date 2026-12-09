"""Automated unit and integration tests for Alzheimer's Phase 6.2 & Phase 7.1 APIs."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pydantic import ValidationError

from backend.api.routes.alzheimers_explainability import (
    global_explanation,
    health as explain_health,
    list_configurations,
    local_explanation,
    model_info,
)
from backend.api.routes.alzheimers_prediction import (
    alzheimers_benchmarking,
    alzheimers_configurations,
    alzheimers_features,
    alzheimers_health,
    alzheimers_metrics,
    alzheimers_models,
    predict_alzheimers,
)
from backend.api.routes.diseases import list_diseases
from backend.api.schemas.alzheimers import (
    AlzheimersExplainRequest,
    AlzheimersPredictRequest,
)


SAMPLE_REDUCED = {
    "Age": 73.0,
    "Gender": 1,
    "Ethnicity": 0,
    "EducationLevel": 2,
    "BMI": 26.5,
    "Smoking": 0,
    "AlcoholConsumption": 3.5,
    "PhysicalActivity": 4.0,
    "DietQuality": 6.5,
    "SleepQuality": 7.0,
    "FamilyHistoryAlzheimers": 1,
    "CardiovascularDisease": 0,
    "Diabetes": 0,
    "Depression": 0,
    "HeadInjury": 0,
    "Hypertension": 1,
    "SystolicBP": 135.0,
    "DiastolicBP": 85.0,
    "CholesterolTotal": 210.0,
    "CholesterolLDL": 120.0,
    "CholesterolHDL": 55.0,
    "CholesterolTriglycerides": 150.0,
}

SAMPLE_FULL = {
    **SAMPLE_REDUCED,
    "MMSE": 18.0,
    "FunctionalAssessment": 4.5,
    "MemoryComplaints": 1,
    "BehavioralProblems": 1,
    "ADL": 3.5,
    "Confusion": 1,
    "Disorientation": 0,
    "PersonalityChanges": 0,
    "DifficultyCompletingTasks": 1,
    "Forgetfulness": 1,
}


def run_tests():
    print("=== Running Alzheimer's Phase 6.2 & Phase 7.1 Automated Verification ===")

    # 1. Multi-disease registry
    diseases = list_diseases()
    assert diseases["success"] is True
    ids = {d["disease_id"] for d in diseases["data"]}
    assert {"breast-cancer-wdbc", "cardiovascular", "alzheimers"}.issubset(ids)
    print("[PASS] Multi-disease registry exposes Breast Cancer, Cardiovascular, and Alzheimer's")

    # 2. Health & configurations
    eh = explain_health()
    assert eh["status"] == "ready"
    assert set(eh["configurations"].keys()) == {"full_assessment", "reduced_screening"}
    ph = alzheimers_health()
    assert ph["status"] == "healthy"
    assert len(list_configurations()["configurations"]) == 2
    assert len(alzheimers_configurations()["configurations"]) == 2
    print("[PASS] Health & configuration discovery for both full_assessment and reduced_screening")

    # 3. Features, models, metrics, benchmarking
    f_full = alzheimers_features("full_assessment")
    f_red = alzheimers_features("reduced_screening")
    assert f_full["feature_count"] == 32
    assert f_red["feature_count"] == 22
    assert "MMSE" in [x["name"] for x in f_full["features"]]
    assert "MMSE" not in [x["name"] for x in f_red["features"]]

    models = alzheimers_models()
    assert models["selected_frozen_models"]["full_assessment"]["model"] == "hybrid"
    assert models["selected_frozen_models"]["reduced_screening"]["model"] == "classical_dnn"

    m_full = alzheimers_metrics("full_assessment")
    m_red = alzheimers_metrics("reduced_screening")
    assert m_full["test_metrics"]["roc_auc"] > 0.85
    assert "confidence_intervals" in m_full and len(m_full["confidence_intervals"]) > 0
    assert "calibration_curve" in m_red and len(m_red["calibration_curve"]) > 0

    bench = alzheimers_benchmarking()
    assert len(bench["summary_statistics"]) > 0
    assert len(bench["repeated_runs"]) > 0
    print("[PASS] Feature schemas, dynamic model discovery, metrics, and benchmarking loaded from artefacts")

    # 4. Input validation tests
    try:
        AlzheimersPredictRequest(configuration="invalid_config", features=SAMPLE_FULL)
        raise AssertionError("Expected ValidationError for invalid configuration")
    except ValidationError:
        pass

    try:
        bad_bp = dict(SAMPLE_FULL, SystolicBP=100.0, DiastolicBP=110.0)
        AlzheimersPredictRequest(configuration="full_assessment", features=bad_bp)
        raise AssertionError("Expected ValidationError when SystolicBP <= DiastolicBP")
    except ValidationError:
        pass

    try:
        extra_field = dict(SAMPLE_REDUCED, UnexpectedCol=1)
        AlzheimersPredictRequest(configuration="reduced_screening", features=extra_field)
        raise AssertionError("Expected ValidationError for unexpected field")
    except ValidationError:
        pass

    try:
        AlzheimersPredictRequest(configuration="full_assessment", features=SAMPLE_REDUCED)
        raise AssertionError("Expected ValidationError when full_assessment is missing cognitive features")
    except ValidationError:
        pass
    print("[PASS] Strict Pydantic v2 input validation (config, BP invariant, extra/missing fields)")

    # 5. Predictions for both configurations
    pred_full = predict_alzheimers(AlzheimersPredictRequest(configuration="full_assessment", features=SAMPLE_FULL))
    pred_red = predict_alzheimers(AlzheimersPredictRequest(configuration="reduced_screening", features=SAMPLE_REDUCED))
    assert abs(pred_full["positive_probability"] + pred_full["negative_probability"] - 1.0) < 1e-6
    assert abs(pred_red["positive_probability"] + pred_red["negative_probability"] - 1.0) < 1e-6
    assert pred_full["classification_threshold"] == 0.5
    assert pred_red["classification_threshold"] == 0.5
    print(
        f"[PASS] Predictions: full_assessment={pred_full['positive_probability']:.4f} ({pred_full['model_architecture']}), "
        f"reduced_screening={pred_red['positive_probability']:.4f} ({pred_red['model_architecture']})"
    )

    # 6. Global & Local SHAP explainability for both configurations
    g_full = global_explanation("full_assessment")
    g_red = global_explanation("reduced_screening")
    assert len(g_full["features"]) == 32
    assert len(g_red["features"]) == 22

    mi_full = model_info("full_assessment")
    mi_red = model_info("reduced_screening")
    assert mi_full["mask_eval_budget"] == 195
    assert mi_red["mask_eval_budget"] == 135

    exp_full_1 = local_explanation(
        AlzheimersExplainRequest(configuration="full_assessment", features=SAMPLE_FULL, enable_cache=True)
    )
    assert exp_full_1["additivity_error"] <= 1e-4
    assert exp_full_1["cache_status"] == "MISS"
    assert len(exp_full_1["feature_contributions"]) == 32
    assert len(exp_full_1["waterfall_coordinates"]) == 32

    exp_full_2 = local_explanation(
        AlzheimersExplainRequest(configuration="full_assessment", features=SAMPLE_FULL, enable_cache=True)
    )
    assert exp_full_2["cache_status"] == "HIT"

    exp_red = local_explanation(
        AlzheimersExplainRequest(configuration="reduced_screening", features=SAMPLE_REDUCED, enable_cache=False)
    )
    assert exp_red["additivity_error"] <= 1e-4
    assert exp_red["cache_status"] == "MISS"
    assert len(exp_red["feature_contributions"]) == 22
    print(
        f"[PASS] SHAP Local Explainability: full additivity_err={exp_full_1['additivity_error']:.2e}, "
        f"reduced additivity_err={exp_red['additivity_error']:.2e}, LRU cache HIT verified"
    )
    print("\nALL ALZHEIMER'S PHASE 6.2 & PHASE 7.1 TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
