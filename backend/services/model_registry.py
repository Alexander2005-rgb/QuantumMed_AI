import json
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = ROOT / "research" / "results" / "cardiovascular" / "benchmarking"
FINAL_EVAL_DIR = ROOT / "research" / "results" / "cardiovascular" / "final_evaluation"

ALZ_BASE_DIR = ROOT / "research" / "results" / "alzheimers"
ALZ_BENCHMARK_DIR = ALZ_BASE_DIR / "benchmarking"
ALZ_FINAL_EVAL_DIR = ALZ_BASE_DIR / "final_evaluation"
ALZ_FINAL_MODEL_DIR = ROOT / "artifacts" / "alzheimers" / "final_model"


def _read_csv_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return pd.read_csv(path).to_dict(orient="records")


def _read_json_safe(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


class MultiDiseaseRegistry:
    """
    Scalable disease registry supporting:
    - Breast Cancer (WDBC)
    - Cardiovascular Disease
    - Alzheimer's Disease (full_assessment & reduced_screening)
    """

    @staticmethod
    def get_diseases() -> List[Dict[str, Any]]:
        alz_full_manifest = _read_json_safe(ALZ_FINAL_MODEL_DIR / "full_assessment" / "selection_manifest.json")
        alz_red_manifest = _read_json_safe(ALZ_FINAL_MODEL_DIR / "reduced_screening" / "selection_manifest.json")
        alz_full_metrics = _read_json_safe(ALZ_FINAL_EVAL_DIR / "full_assessment" / "test_metrics.json")
        alz_red_metrics = _read_json_safe(ALZ_FINAL_EVAL_DIR / "reduced_screening" / "test_metrics.json")

        return [
            {
                "disease_id": "breast-cancer-wdbc",
                "id": "breast-cancer-wdbc",
                "name": "Breast Cancer (WDBC)",
                "description": "Wisconsin Diagnostic Breast Cancer nuclear morphometry classification comparing classical and quantum architectures.",
                "feature_count": 30,
                "encoded_feature_count": 30,
                "supported_configurations": ["standard_wdbc"],
                "supported_models": ["classical-dnn", "hybrid-cqc", "pennylane-qnn", "qsvm-qiskit", "vqc-qiskit"],
                "selected_model": "classical-dnn",
                "model_architecture": "Classical Deep Neural Network",
                "model_version": "1.0.0",
                "quantum_parameter_count": 0,
                "evaluation_metrics": {
                    "accuracy": 0.9767,
                    "roc_auc": 1.0,
                    "sensitivity": 0.9375,
                    "specificity": 1.0,
                    "f1_score": 0.9677,
                    "mcc": 0.9508
                },
                "explainability_available": True,
                "api_endpoints": {
                    "predict": "/api/predictions",
                    "explain": "/api/explainability/local",
                    "global_importance": "/api/explainability/global"
                },
                "model_readiness_status": "production_frozen",
                "status": "active",
                "research_status": "completed_frozen",
                "dataset_source": "UCI Machine Learning Repository (569 samples)"
            },
            {
                "disease_id": "cardiovascular",
                "id": "cardiovascular",
                "name": "Cardiovascular Disease",
                "description": "Cardiovascular disease risk assessment comparing 10 models (Classical ML, QSVM, VQC, QNN, and Hybrid QNN).",
                "feature_count": 11,
                "encoded_feature_count": 16,
                "supported_configurations": ["standard_cardio"],
                "supported_models": [
                    "hybrid-quantum", "classical-dnn", "logistic-regression",
                    "random-forest", "svm", "xgboost", "qsvm", "vqc", "qnn"
                ],
                "selected_model": "hybrid-quantum",
                "model_architecture": "Hybrid Quantum-Classical Neural Network",
                "model_version": "1.0.0",
                "quantum_parameter_count": 24,
                "evaluation_metrics": {
                    "accuracy": 0.7328,
                    "roc_auc": 0.7961,
                    "sensitivity": 0.7104,
                    "specificity": 0.7551,
                    "f1_score": 0.7247,
                    "brier_score": 0.1873
                },
                "explainability_available": True,
                "api_endpoints": {
                    "predict": "/api/cardiovascular/predict",
                    "explain": "/api/cardiovascular/explainability/local",
                    "global_importance": "/api/cardiovascular/explainability/global",
                    "metrics": "/api/cardiovascular/metrics",
                    "benchmarking": "/api/cardiovascular/benchmarking"
                },
                "model_readiness_status": "production_frozen",
                "status": "active",
                "research_status": "completed_frozen",
                "dataset_source": "Kaggle Cardiovascular Disease Dataset (70,000 records)"
            },
            {
                "disease_id": "alzheimers",
                "id": "alzheimers",
                "name": "Alzheimer's Disease",
                "description": "Synthetic tabular Alzheimer's classification supporting Full Assessment (32 features) and Reduced Screening (22 features).",
                "feature_count": 32,
                "encoded_feature_count": 38,
                "supported_configurations": [
                    {
                        "id": "full_assessment",
                        "raw_feature_count": 32,
                        "encoded_feature_count": 38,
                        "selected_model": alz_full_manifest.get("model", "hybrid"),
                        "model_version": alz_full_manifest.get("checkpoint_sha256", "")[:12],
                        "quantum_parameter_count": alz_full_metrics.get("quantum_parameters", 24),
                    },
                    {
                        "id": "reduced_screening",
                        "raw_feature_count": 22,
                        "encoded_feature_count": 28,
                        "selected_model": alz_red_manifest.get("model", "classical_dnn"),
                        "model_version": alz_red_manifest.get("checkpoint_sha256", "")[:12],
                        "quantum_parameter_count": alz_red_metrics.get("quantum_parameters", 0),
                    }
                ],
                "supported_models": [
                    "hybrid", "classical_dnn", "logistic_regression",
                    "random_forest", "svm", "xgboost", "qsvm", "vqc", "qnn"
                ],
                "selected_model": alz_full_manifest.get("model", "hybrid"),
                "model_architecture": "Dynamic per configuration (Hybrid QNN / Classical DNN)",
                "model_version": alz_full_manifest.get("checkpoint_sha256", "")[:12],
                "quantum_parameter_count": alz_full_metrics.get("quantum_parameters", 24),
                "evaluation_metrics": {
                    "full_assessment": alz_full_metrics,
                    "reduced_screening": alz_red_metrics,
                },
                "explainability_available": True,
                "api_endpoints": {
                    "predict": "/api/alzheimers/predict",
                    "explain": "/api/alzheimers/explainability/local",
                    "global_importance": "/api/alzheimers/explainability/global",
                    "configurations": "/api/alzheimers/configurations",
                    "metrics": "/api/alzheimers/metrics",
                    "benchmarking": "/api/alzheimers/benchmarking",
                },
                "model_readiness_status": "production_frozen",
                "status": "active",
                "research_status": "completed_frozen",
                "dataset_source": "Synthetic Tabular Alzheimer's Dataset (2,149 records)"
            }
        ]

    @staticmethod
    def get_cardiovascular_metrics() -> Dict[str, Any]:
        final_test_json = FINAL_EVAL_DIR / "test_evaluation_metrics.json"
        ci_csv = FINAL_EVAL_DIR / "confidence_intervals.csv"
        manifest_json = ROOT / "artifacts" / "cardiovascular" / "final_model" / "selection_manifest.json"
        manifest = _read_json_safe(manifest_json)

        return {
            "disease": "cardiovascular",
            "selected_model": manifest.get("model", "hybrid"),
            "model_version": manifest.get("version", "1.0.0"),
            "checkpoint_sha256": manifest.get("checkpoint_sha256"),
            "preprocessor_sha256": manifest.get("preprocessor_sha256"),
            "test_evaluation_metrics": _read_json_safe(final_test_json),
            "bootstrap_confidence_intervals": _read_csv_records(ci_csv),
            "research_disclaimer": "Research and benchmarking platform only; not certified for clinical diagnosis."
        }

    @staticmethod
    def get_cardiovascular_benchmarking() -> Dict[str, Any]:
        return {
            "disease": "cardiovascular",
            "full_dataset_models": [
                "Logistic Regression", "Random Forest", "SVM", "XGBoost", "Classical DNN", "Hybrid QNN"
            ],
            "matched_subset_quantum_models": [
                "Matched Classical SVM", "Qiskit QSVM", "Qiskit VQC", "PennyLane QNN"
            ],
            "dataset_partition_note": (
                "Full-dataset models evaluated on 70,000 records. "
                "Matched quantum models evaluated on 4-feature PCA subsets due to quantum simulator state-vector constraints."
            ),
            "summary_statistics": _read_csv_records(BENCHMARK_DIR / "summary_statistics.csv"),
            "paired_statistics": _read_csv_records(BENCHMARK_DIR / "paired_statistics.csv"),
            "repeated_runs": _read_csv_records(BENCHMARK_DIR / "repeated_runs.csv"),
            "final_test_metrics": _read_json_safe(FINAL_EVAL_DIR / "test_evaluation_metrics.json"),
            "confidence_intervals": _read_csv_records(FINAL_EVAL_DIR / "confidence_intervals.csv"),
            "research_disclaimer": "Research and benchmarking platform only; not certified for clinical diagnosis."
        }

    @staticmethod
    def get_alzheimers_models() -> Dict[str, Any]:
        full_manifest = _read_json_safe(ALZ_FINAL_MODEL_DIR / "full_assessment" / "selection_manifest.json")
        red_manifest = _read_json_safe(ALZ_FINAL_MODEL_DIR / "reduced_screening" / "selection_manifest.json")
        return {
            "disease": "alzheimers",
            "selected_frozen_models": {
                "full_assessment": {
                    "model": full_manifest.get("model"),
                    "seed": full_manifest.get("seed"),
                    "version": full_manifest.get("checkpoint_sha256", "")[:12],
                    "threshold": full_manifest.get("classification_threshold", 0.5),
                    "raw_features": 32,
                    "encoded_features": 38,
                },
                "reduced_screening": {
                    "model": red_manifest.get("model"),
                    "seed": red_manifest.get("seed"),
                    "version": red_manifest.get("checkpoint_sha256", "")[:12],
                    "threshold": red_manifest.get("classification_threshold", 0.5),
                    "raw_features": 22,
                    "encoded_features": 28,
                },
            },
            "classical_baselines": _read_csv_records(ALZ_BASE_DIR / "classical" / "all_classical_results.csv"),
            "qsvm_comparison": _read_csv_records(ALZ_BASE_DIR / "qsvm" / "paired_roc_auc_differences.csv"),
            "vqc_comparison": _read_csv_records(ALZ_BASE_DIR / "vqc" / "all_vqc_results.csv"),
            "qnn_comparison": _read_csv_records(ALZ_BASE_DIR / "qnn" / "all_qnn_results.csv"),
        }

    @staticmethod
    def get_alzheimers_metrics(configuration: str = "full_assessment") -> Dict[str, Any]:
        eval_dir = ALZ_FINAL_EVAL_DIR / configuration
        manifest = _read_json_safe(ALZ_FINAL_MODEL_DIR / configuration / "selection_manifest.json")
        return {
            "disease": "alzheimers",
            "configuration": configuration,
            "selected_model": manifest.get("model"),
            "model_version": manifest.get("checkpoint_sha256", "")[:12],
            "seed": manifest.get("seed"),
            "checkpoint_sha256": manifest.get("checkpoint_sha256"),
            "preprocessor_sha256": manifest.get("preprocessor_sha256"),
            "test_metrics": _read_json_safe(eval_dir / "test_metrics.json"),
            "confidence_intervals": _read_csv_records(eval_dir / "confidence_intervals.csv"),
            "calibration_curve": _read_csv_records(eval_dir / "calibration_points.csv"),
            "validation_vs_test": _read_csv_records(eval_dir / "validation_vs_test.csv"),
            "research_disclaimer": "Research and educational use only; synthetic dataset classification, not a medical diagnosis.",
        }

    @staticmethod
    def get_alzheimers_benchmarking() -> Dict[str, Any]:
        return {
            "disease": "alzheimers",
            "experimental_groups": {
                "full_dataset": [
                    "Logistic Regression", "Random Forest", "SVM", "XGBoost", "Classical DNN", "Hybrid QNN"
                ],
                "matched_4_feature_pca": [
                    "Matched Classical SVM", "Qiskit QSVM", "Qiskit VQC", "PennyLane QNN"
                ],
            },
            "dataset_partition_note": (
                "Full-dataset classical & hybrid models use all encoded features (38 for full_assessment, 28 for reduced_screening). "
                "Standalone quantum models (QSVM, VQC, QNN) and Matched Classical SVM use 4-feature PCA projections."
            ),
            "summary_statistics": _read_csv_records(ALZ_BENCHMARK_DIR / "summary_statistics.csv"),
            "paired_statistics": _read_csv_records(ALZ_BENCHMARK_DIR / "paired_statistics.csv"),
            "repeated_runs": _read_csv_records(ALZ_BENCHMARK_DIR / "repeated_runs.csv"),
            "seed_differences": _read_csv_records(ALZ_BENCHMARK_DIR / "seed_differences.csv"),
            "classical_all_results": _read_csv_records(ALZ_BASE_DIR / "classical" / "all_classical_results.csv"),
            "qsvm_results": {
                "full_assessment": _read_csv_records(ALZ_BASE_DIR / "qsvm" / "full_assessment" / "qsvm_comparison.csv"),
                "reduced_screening": _read_csv_records(ALZ_BASE_DIR / "qsvm" / "reduced_screening" / "qsvm_comparison.csv"),
            },
            "vqc_results": _read_csv_records(ALZ_BASE_DIR / "vqc" / "all_vqc_results.csv"),
            "qnn_results": _read_csv_records(ALZ_BASE_DIR / "qnn" / "all_qnn_results.csv"),
            "full_assessment_test": _read_json_safe(ALZ_FINAL_EVAL_DIR / "full_assessment" / "test_metrics.json"),
            "reduced_screening_test": _read_json_safe(ALZ_FINAL_EVAL_DIR / "reduced_screening" / "test_metrics.json"),
            "research_disclaimer": "Research and educational use only; simulator-based results without unsupported quantum advantage claims.",
        }
