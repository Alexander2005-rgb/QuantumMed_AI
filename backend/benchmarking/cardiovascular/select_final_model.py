
import json
import shutil
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from run_repeated_experiments import (
    sha256,
    save_json,
    SEEDS
)


# ========================================
# 1. CONFIGURATION
# ========================================

ROOT = Path(__file__).resolve().parents[3]

BENCHMARK_DIR = (
    ROOT / "research" / "results"
    / "cardiovascular" / "benchmarking"
)

RUNS_DIR = BENCHMARK_DIR / "runs"

FINAL_DIR = (
    ROOT / "artifacts"
    / "cardiovascular" / "final_model"
)

DATA_DIR = (
    ROOT / "datasets" / "processed"
    / "cardiovascular" / "classical"
)

PREPROCESSOR_PATH = (
    ROOT / "artifacts" / "cardiovascular"
    / "preprocessors"
    / "cardio_preprocessor.joblib"
)

FINAL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MANIFEST_PATH = (
    FINAL_DIR / "selection_manifest.json"
)

CHECKPOINT_PATH = (
    FINAL_DIR / "selected_model.pth"
)

MODELS = ["dnn", "hybrid"]

THRESHOLD = 0.5


# ========================================
# 2. PREVENT MODEL RESELECTION
# ========================================

if MANIFEST_PATH.exists():

    raise RuntimeError(

        "A final model has already been frozen. "

        "Do not change the selected model after "
        "opening the test dataset."
    )


# ========================================
# 3. VERIFY BENCHMARK CONFIGURATION
# ========================================

config_path = (
    BENCHMARK_DIR / "experiment_config.json"
)

with open(
    config_path,
    encoding="utf-8"
) as file:

    config = json.load(file)

if (
    config["mode"] != "full"
    or config["seeds"] != SEEDS
    or config["test_set_used"]
    or config["threshold"] != THRESHOLD
):

    raise ValueError(
        "Invalid benchmarking configuration"
    )

for filename, hash_key in [

    ("cardio_train.csv", "train_sha256"),

    ("cardio_validation.csv", "validation_sha256")

]:

    if sha256(DATA_DIR / filename) != config[hash_key]:

        raise RuntimeError(
            f"Dataset changed: {filename}"
        )


# ========================================
# 4. VERIFY ALL TEN RUNS
# ========================================

results = []

for model in MODELS:

    for seed in SEEDS:

        run_name = f"{model}_seed_{seed}"

        metrics_path = (
            RUNS_DIR
            / f"{run_name}_metrics.json"
        )

        with open(
            metrics_path,
            encoding="utf-8"
        ) as file:

            metrics = json.load(file)

        if (
            metrics["model"] != model
            or metrics["seed"] != seed
            or metrics["test_set_used"]
            or metrics["threshold"] != THRESHOLD
            or metrics["train_samples"]
            != config["train_samples"]
            or metrics["validation_samples"]
            != config["validation_samples"]
        ):

            raise RuntimeError(
                f"Invalid run: {run_name}"
            )

        required_files = {

            f"{run_name}.pth":
                "checkpoint_sha256",

            f"{run_name}_history.csv":
                "history_sha256",

            f"{run_name}_predictions.csv":
                "predictions_sha256"
        }

        for filename, hash_key in (
            required_files.items()
        ):

            if sha256(
                RUNS_DIR / filename
            ) != metrics[hash_key]:

                raise RuntimeError(
                    f"Run integrity failed: {filename}"
                )

        results.append(metrics)

results = pd.DataFrame(results)

selection_metrics = [

    "roc_auc",

    "sensitivity",

    "f1_score"
]

if len(results) != 10:

    raise ValueError(
        "Ten completed runs are required"
    )

if not np.isfinite(
    results[selection_metrics].to_numpy()
).all():

    raise ValueError(
        "Invalid validation metrics"
    )

print("All ten benchmarking runs verified.")


# ========================================
# 5. COMPARE MODEL FAMILIES
# ========================================

family_statistics = []

for model in MODELS:

    subset = results[
        results["model"] == model
    ]

    family_statistics.append({

        "model": model,

        "runs": int(len(subset)),

        "mean_roc_auc": float(
            subset["roc_auc"].mean()
        ),

        "std_roc_auc": float(
            subset["roc_auc"].std(ddof=1)
        ),

        "mean_sensitivity": float(
            subset["sensitivity"].mean()
        ),

        "mean_f1_score": float(
            subset["f1_score"].mean()
        ),

        "mean_accuracy": float(
            subset["accuracy"].mean()
        ),

        "mean_brier_score": float(
            subset["brier_score"].mean()
        ),

        "mean_training_time_seconds": float(
            subset["training_time_seconds"].mean()
        )
    })

ranking = sorted(

    family_statistics,

    key=lambda row: (

        -row["mean_roc_auc"],

        -row["mean_sensitivity"],

        -row["mean_f1_score"],

        0 if row["model"] == "dnn" else 1
    )
)

winner = ranking[0]

selected_model = winner["model"]


# ========================================
# 6. SELECT REPRESENTATIVE SEED
# ========================================

candidates = results.loc[

    results["model"] == selected_model

].copy()

candidates["distance_from_mean"] = (

    candidates["roc_auc"]

    - winner["mean_roc_auc"]

).abs()

candidates = candidates.sort_values(

    ["distance_from_mean", "seed"],

    ascending=[True, True]
)

selected = candidates.iloc[0]

selected_seed = int(selected["seed"])

source_checkpoint = (

    RUNS_DIR

    / f"{selected_model}_seed_{selected_seed}.pth"
)

print("\nMODEL FAMILY COMPARISON")

print(
    pd.DataFrame(ranking).to_string(
        index=False
    )
)

print("\nSelected model:", selected_model)

print("Selected seed:", selected_seed)

print(

    "Selected validation ROC-AUC:",

    round(float(selected["roc_auc"]), 4)
)


# ========================================
# 7. FREEZE CHECKPOINT
# ========================================

shutil.copy2(

    source_checkpoint,

    CHECKPOINT_PATH
)

checkpoint_hash = sha256(CHECKPOINT_PATH)

if checkpoint_hash != selected[
    "checkpoint_sha256"
]:

    raise RuntimeError(
        "Copied checkpoint verification failed"
    )


# ========================================
# 8. CREATE SELECTION MANIFEST
# ========================================

manifest = {

    "project": "QuantumMed AI",

    "disease": "cardiovascular",

    "selection_status": "frozen",

    "selected_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "model": selected_model,

    "seed": selected_seed,

    "input_features": 16,

    "feature_columns": config[
        "feature_columns"
    ],

    "classification_threshold": THRESHOLD,

    "checkpoint": "selected_model.pth",

    "checkpoint_sha256": checkpoint_hash,

    "source_checkpoint": str(
        source_checkpoint.relative_to(ROOT)
    ),

    "preprocessor": str(
        PREPROCESSOR_PATH.relative_to(ROOT)
    ),

    "preprocessor_sha256": sha256(
        PREPROCESSOR_PATH
    ),

    "benchmark_config_sha256": sha256(
        config_path
    ),

    "source_hashes": config["source_hashes"],

    "versions": config["versions"],

    "train_sha256": config["train_sha256"],

    "validation_sha256": config[
        "validation_sha256"
    ],

    "selection_rule": [

        "Highest mean validation ROC-AUC",

        "Highest mean validation sensitivity",

        "Highest mean validation F1-score",

        "Prefer classical DNN in a complete tie"
    ],

    "checkpoint_selection_rule": (
        "Closest validation ROC-AUC to "
        "the winning family mean; "
        "lowest seed breaks ties"
    ),

    "model_family_statistics": ranking,

    "selected_validation_roc_auc": float(
        selected["roc_auc"]
    ),

    "selected_validation_accuracy": float(
        selected["accuracy"]
    ),

    "selected_validation_sensitivity": float(
        selected["sensitivity"]
    ),

    "selected_validation_f1_score": float(
        selected["f1_score"]
    ),

    "best_epoch": int(
        selected["best_epoch"]
    ),

    "parameter_count": int(
        selected["parameter_count"]
    ),

    "quantum_parameters": int(
        selected["quantum_parameters"]
    ),

    "bootstrap_resamples": 2000,

    "bootstrap_seed": 2026,

    "bootstrap_confidence_level": 0.95,

    "target": "cardio",

    "target_definition": (
        "Recorded cardiovascular disease "
        "status in the dataset"
    ),

    "test_set_used_at_selection": False,

    "research_only": True
}

save_json(

    manifest,

    MANIFEST_PATH
)

print("\nFINAL MODEL FROZEN SUCCESSFULLY")

print("Checkpoint:", CHECKPOINT_PATH)

print("Manifest:", MANIFEST_PATH)

print("SHA-256:", checkpoint_hash)

print("Test dataset has not been loaded.")
