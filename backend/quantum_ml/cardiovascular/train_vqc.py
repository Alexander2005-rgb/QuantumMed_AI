
import json
import time
import hashlib

from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    brier_score_loss,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)

from vqc_model import CardiovascularVQC


# ========================================
# 1. CONFIGURATION
# ========================================

ROOT = Path(__file__).resolve().parents[3]

QSVM_DIR = (
    ROOT / "research" / "results"
    / "cardiovascular" / "qsvm"
)

RESULT_DIR = (
    ROOT / "research" / "results"
    / "cardiovascular" / "vqc"
)

MODEL_DIR = (
    ROOT / "artifacts" / "cardiovascular"
    / "quantum_models"
)

FIGURE_DIR = RESULT_DIR / "figures"

for directory in [
    MODEL_DIR,
    RESULT_DIR,
    FIGURE_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

SEED = 42
NUM_QUBITS = 4
SHOTS = 1024
MAXITER = 100
THRESHOLD = 0.5

TARGET = "cardio"

FEATURE_COLUMNS = [
    f"q_feature_{i}"
    for i in range(NUM_QUBITS)
]

TRAIN_PATH = (
    QSVM_DIR / "quantum_train_subset.csv"
)

VAL_PATH = (
    QSVM_DIR / "quantum_validation_subset.csv"
)

MODEL_PATH = (
    MODEL_DIR / "cardiovascular_vqc.joblib"
)


# ========================================
# 2. LOAD EXISTING QSVM SUBSETS
# ========================================

train_df = pd.read_csv(TRAIN_PATH)

val_df = pd.read_csv(VAL_PATH)

required_columns = set(
    FEATURE_COLUMNS
    + [TARGET, "source_row_index"]
)

for df in [train_df, val_df]:

    if not required_columns.issubset(
        df.columns
    ):

        raise ValueError(
            "Required subset columns missing"
        )

    if not df["source_row_index"].is_unique:

        raise ValueError(
            "Duplicate source row indices"
        )

    if set(df[TARGET].unique()) != {0, 1}:

        raise ValueError(
            "Both binary classes required"
        )

if len(train_df) != 200 or len(val_df) != 100:

    raise ValueError(
        "Expected original 200/100 QSVM subsets"
    )

X_train = train_df[
    FEATURE_COLUMNS
].to_numpy(dtype=float)

y_train = train_df[
    TARGET
].to_numpy(dtype=int)

X_val = val_df[
    FEATURE_COLUMNS
].to_numpy(dtype=float)

y_val = val_df[
    TARGET
].to_numpy(dtype=int)

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Quantum features:", X_train.shape[1])


# ========================================
# 3. INITIALISE MODEL
# ========================================

model = CardiovascularVQC(

    num_qubits=NUM_QUBITS,

    feature_reps=2,

    ansatz_reps=2,

    maxiter=MAXITER,

    shots=SHOTS,

    seed=SEED
)

print(
    "Trainable quantum parameters:",
    model.model.ansatz.num_parameters
)


# ========================================
# 4. TRAIN VQC
# ========================================

start = time.perf_counter()

model.fit(
    X_train,
    y_train
)

training_time = (
    time.perf_counter() - start
)

model.save(MODEL_PATH)

history_df = pd.DataFrame(
    model.history
)

history_df.to_csv(

    RESULT_DIR / "training_history.csv",

    index=False
)

print("Saved checkpoint:", MODEL_PATH)


# ========================================
# 5. VALIDATION PREDICTIONS
# ========================================

start = time.perf_counter()

probabilities = model.predict_proba(
    X_val
)[:, 1]

inference_time = (
    time.perf_counter() - start
)

predicted = (
    probabilities >= THRESHOLD
).astype(int)

tn, fp, fn, tp = confusion_matrix(

    y_val,

    predicted,

    labels=[0, 1]

).ravel()


# ========================================
# 6. VALIDATION METRICS
# ========================================

metrics = {

    "model": "vqc",

    "accuracy": float(
        accuracy_score(y_val, predicted)
    ),

    "precision": float(
        precision_score(
            y_val,
            predicted,
            zero_division=0
        )
    ),

    "sensitivity": float(
        recall_score(
            y_val,
            predicted,
            zero_division=0
        )
    ),

    "specificity": float(
        tn / (tn + fp)
        if tn + fp else 0
    ),

    "f1_score": float(
        f1_score(
            y_val,
            predicted,
            zero_division=0
        )
    ),

    "roc_auc": float(
        roc_auc_score(
            y_val,
            probabilities
        )
    ),

    "average_precision": float(
        average_precision_score(
            y_val,
            probabilities
        )
    ),

    "mcc": float(
        matthews_corrcoef(
            y_val,
            predicted
        )
    ),

    "brier_score": float(
        brier_score_loss(
            y_val,
            probabilities
        )
    ),

    "true_negative": int(tn),
    "false_positive": int(fp),
    "false_negative": int(fn),
    "true_positive": int(tp),

    "training_time_seconds": training_time,

    "inference_time_seconds": inference_time,

    "train_samples": len(X_train),

    "validation_samples": len(X_val),

    "feature_count": NUM_QUBITS,

    "num_qubits": NUM_QUBITS,

    "trainable_parameters": int(
        len(model.weights)
    ),

    "shots": SHOTS,

    "objective_evaluations": len(
        model.history
    ),

    "threshold": THRESHOLD,

    "seed": SEED,

    "test_set_used": False,

    "research_only": True
}

with open(

    RESULT_DIR / "validation_metrics.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# ========================================
# 7. SAVE VALIDATION PREDICTIONS
# ========================================

predictions_df = pd.DataFrame({

    "source_row_index": val_df[
        "source_row_index"
    ].to_numpy(),

    "actual": y_val,

    "predicted": predicted,

    "positive_probability": probabilities
})

predictions_df.to_csv(

    RESULT_DIR / "validation_predictions.csv",

    index=False
)


# ========================================
# 8. LOSS CURVE
# ========================================

plt.figure(figsize=(9, 5))

plt.plot(

    history_df["evaluation"],

    history_df["loss"],

    label="Training objective"
)

plt.xlabel("Objective Evaluation")
plt.ylabel("Cross-Entropy Objective")
plt.title("Cardiovascular VQC Optimisation")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(

    FIGURE_DIR / "training_loss.png",

    dpi=300
)

plt.close()


# ========================================
# 9. CONFUSION MATRIX
# ========================================

fig, ax = plt.subplots(figsize=(6, 5))

ConfusionMatrixDisplay(

    confusion_matrix=confusion_matrix(
        y_val,
        predicted,
        labels=[0, 1]
    ),

    display_labels=[
        "Negative",
        "Positive"
    ]

).plot(

    ax=ax,

    cmap="Blues",

    colorbar=False
)

ax.set_title(
    "Cardiovascular VQC Confusion Matrix"
)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR / "confusion_matrix.png",

    dpi=300
)

plt.close(fig)


# ========================================
# 10. LOAD PREVIOUS QSVM RESULTS
# ========================================

previous_results = pd.read_csv(

    QSVM_DIR / "qsvm_comparison.csv"
)

baseline_predictions = {}

for name in [

    "qsvm",

    "matched_classical_svm"

]:

    baseline = pd.read_csv(

        QSVM_DIR / "predictions"
        / f"{name}_predictions.csv"
    )

    # Align and verify validation records.

    aligned = baseline.set_index(

        "source_row_index",

        verify_integrity=True

    ).loc[val_df["source_row_index"]]

    if not np.array_equal(

        aligned["actual"].to_numpy(),

        y_val
    ):

        raise ValueError(
            f"Validation label mismatch: {name}"
        )

    baseline_predictions[name] = aligned[
        "positive_probability"
    ].to_numpy()


# ========================================
# 11. COMBINE MODEL RESULTS
# ========================================

comparison = pd.concat(

    [
        previous_results,
        pd.DataFrame([metrics])
    ],

    ignore_index=True
)

comparison = comparison.sort_values(

    "roc_auc",

    ascending=False
)

comparison.to_csv(

    RESULT_DIR / "model_comparison.csv",

    index=False
)


# ========================================
# 12. COMBINED ROC CURVE
# ========================================

all_probabilities = {

    **baseline_predictions,

    "vqc": probabilities
}

plt.figure(figsize=(8, 6))

for name, scores in all_probabilities.items():

    fpr, tpr, _ = roc_curve(
        y_val,
        scores
    )

    auc = roc_auc_score(
        y_val,
        scores
    )

    plt.plot(

        fpr,

        tpr,

        label=f"{name} (AUC={auc:.4f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Cardiovascular Quantum ML Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(

    FIGURE_DIR / "roc_comparison.png",

    dpi=300
)

plt.close()


# ========================================
# 13. METRIC COMPARISON CHART
# ========================================

ax = comparison.set_index("model")[[

    "accuracy",

    "sensitivity",

    "specificity",

    "f1_score",

    "roc_auc"

]].plot(

    kind="bar",

    figsize=(12, 6),

    rot=10
)

ax.set_ylim(0, 1)

ax.set_ylabel("Validation Score")

ax.set_title(
    "QSVM vs VQC vs Classical SVM"
)

ax.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(

    FIGURE_DIR / "metric_comparison.png",

    dpi=300
)

plt.close()


# ========================================
# 14. EXPERIMENT METADATA
# ========================================

metadata = {

    "experiment": "Cardiovascular VQC",

    "feature_map": "ZZFeatureMap",

    "feature_map_repetitions": 2,

    "ansatz": "RealAmplitudes",

    "ansatz_repetitions": 2,

    "entanglement": "linear",

    "optimizer": "COBYLA",

    "maxiter": MAXITER,

    "shots": SHOTS,

    "seed": SEED,

    "execution": "StatevectorSampler",

    "feature_columns": FEATURE_COLUMNS,

    "train_subset_sha256": hashlib.sha256(

        TRAIN_PATH.read_bytes()

    ).hexdigest(),

    "validation_subset_sha256": hashlib.sha256(

        VAL_PATH.read_bytes()

    ).hexdigest(),

    "qiskit_version": version("qiskit"),

    "qml_version": version(
        "qiskit-machine-learning"
    ),

    "matched_qsvm_subsets": True,

    "test_set_used": False,

    "research_only": True
}

with open(

    RESULT_DIR / "experiment_metadata.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


# ========================================
# 15. FINAL SUMMARY
# ========================================

print("\nVQC VALIDATION RESULTS")

for key, value in metrics.items():

    if isinstance(value, float):

        print(f"{key}: {value:.4f}")

    else:

        print(f"{key}: {value}")


print("\nMATCHED MODEL COMPARISON")

print(

    comparison[[

        "model",

        "accuracy",

        "sensitivity",

        "specificity",

        "f1_score",

        "roc_auc",

        "training_time_seconds"

    ]].to_string(index=False)
)

print("\nVQC experiment completed successfully.")

print("Model:", MODEL_PATH)

print("Results:", RESULT_DIR)
