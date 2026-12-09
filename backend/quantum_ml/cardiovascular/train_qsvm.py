
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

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

from qsvm_model import CardiovascularQSVM


# ========================================
# 1. CONFIGURATION
# ========================================

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = (
    ROOT / "datasets" / "processed"
    / "cardiovascular" / "quantum"
)

MODEL_DIR = (
    ROOT / "artifacts" / "cardiovascular"
    / "quantum_models"
)

RESULT_DIR = (
    ROOT / "research" / "results"
    / "cardiovascular" / "qsvm"
)

METRIC_DIR = RESULT_DIR / "metrics"
PRED_DIR = RESULT_DIR / "predictions"
KERNEL_DIR = RESULT_DIR / "kernels"
FIGURE_DIR = RESULT_DIR / "figures"

for directory in [
    MODEL_DIR,
    RESULT_DIR,
    METRIC_DIR,
    PRED_DIR,
    KERNEL_DIR,
    FIGURE_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

SEED = 42
NUM_QUBITS = 4
REPS = 2
TRAIN_SAMPLES = 200
VAL_SAMPLES = 100
THRESHOLD = 0.5
TARGET = "cardio"

FEATURE_COLUMNS = [
    "q_feature_0",
    "q_feature_1",
    "q_feature_2",
    "q_feature_3"
]


# ========================================
# 2. LOAD QUANTUM DATASETS
# ========================================

train_df = pd.read_csv(
    DATA_DIR / "cardio_train_quantum.csv"
)

val_df = pd.read_csv(
    DATA_DIR / "cardio_validation_quantum.csv"
)

for df in [train_df, val_df]:

    if not set(
        FEATURE_COLUMNS + [TARGET]
    ).issubset(df.columns):

        raise ValueError(
            "Required quantum columns missing"
        )

    if set(df[TARGET].unique()) != {0, 1}:

        raise ValueError(
            "Expected binary target classes"
        )

    values = df[
        FEATURE_COLUMNS
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():

        raise ValueError(
            "Non-finite quantum features"
        )

    if (
        values.min() < -1e-8
        or values.max() > np.pi + 1e-8
    ):

        raise ValueError(
            "Quantum features must be in [0, pi]"
        )

print("Full training dataset:", train_df.shape)
print("Full validation dataset:", val_df.shape)


# ========================================
# 3. STRATIFIED SAMPLING
# ========================================

def stratified_sample(df, sample_size):

    if sample_size >= len(df):
        return df.copy()

    sampled, _ = train_test_split(
        df,
        train_size=sample_size,
        stratify=df[TARGET],
        random_state=SEED
    )

    return sampled.copy()


train_subset = stratified_sample(
    train_df,
    TRAIN_SAMPLES
)

val_subset = stratified_sample(
    val_df,
    VAL_SAMPLES
)

# Preserve original processed-row indices
# for reproducibility and fair comparisons.

train_subset.insert(
    0,
    "source_row_index",
    train_subset.index
)

val_subset.insert(
    0,
    "source_row_index",
    val_subset.index
)

train_subset.to_csv(
    RESULT_DIR / "quantum_train_subset.csv",
    index=False
)

val_subset.to_csv(
    RESULT_DIR / "quantum_validation_subset.csv",
    index=False
)

X_train = train_subset[
    FEATURE_COLUMNS
].to_numpy(dtype=float)

y_train = train_subset[
    TARGET
].to_numpy(dtype=int)

X_val = val_subset[
    FEATURE_COLUMNS
].to_numpy(dtype=float)

y_val = val_subset[
    TARGET
].to_numpy(dtype=int)

print("\nSelected training samples:", len(X_train))
print("Selected validation samples:", len(X_val))

print("\nTraining class distribution:")
print(train_subset[TARGET].value_counts())

print("\nValidation class distribution:")
print(val_subset[TARGET].value_counts())


# ========================================
# 4. EVALUATION FUNCTION
# ========================================

def evaluate(
    model_name,
    actual,
    probabilities,
    training_time,
    inference_time
):

    predicted = (
        probabilities >= THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "model": model_name,

        "accuracy": float(
            accuracy_score(actual, predicted)
        ),

        "precision": float(
            precision_score(
                actual,
                predicted,
                zero_division=0
            )
        ),

        "sensitivity": float(
            recall_score(
                actual,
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
                actual,
                predicted,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                actual,
                probabilities
            )
        ),

        "average_precision": float(
            average_precision_score(
                actual,
                probabilities
            )
        ),

        "mcc": float(
            matthews_corrcoef(
                actual,
                predicted
            )
        ),

        "brier_score": float(
            brier_score_loss(
                actual,
                probabilities
            )
        ),

        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),

        "training_time_seconds": float(
            training_time
        ),

        "inference_time_seconds": float(
            inference_time
        ),

        "train_samples": len(X_train),
        "validation_samples": len(X_val),
        "feature_count": NUM_QUBITS,
        "threshold": THRESHOLD,
        "seed": SEED,
        "test_set_used": False,
        "research_only": True
    }

    with open(
        METRIC_DIR / f"{model_name}_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    pd.DataFrame({

        "source_row_index": val_subset[
            "source_row_index"
        ].to_numpy(),

        "actual": actual,
        "predicted": predicted,
        "positive_probability": probabilities

    }).to_csv(

        PRED_DIR / f"{model_name}_predictions.csv",

        index=False
    )

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        ),
        display_labels=["Negative", "Positive"]

    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(
        f"{model_name} - Confusion Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / f"{model_name}_confusion.png",
        dpi=300
    )

    plt.close(fig)

    return metrics


# ========================================
# 5. TRAIN QUANTUM SVM
# ========================================

print("\n" + "=" * 50)
print("TRAINING CARDIOVASCULAR QSVM")
print("=" * 50)

qsvm = CardiovascularQSVM(
    num_qubits=NUM_QUBITS,
    reps=REPS,
    C=1.0,
    seed=SEED
)

start = time.perf_counter()

qsvm.fit(
    X_train,
    y_train
)

qsvm_training_time = (
    time.perf_counter() - start
)

# Calculate validation kernel once.

start = time.perf_counter()

val_kernel = qsvm.prediction_kernel(
    X_val
)

qsvm_probabilities = (
    qsvm.classifier.predict_proba(
        val_kernel
    )[:, 1]
)

qsvm_inference_time = (
    time.perf_counter() - start
)

qsvm_metrics = evaluate(
    "qsvm",
    y_val,
    qsvm_probabilities,
    qsvm_training_time,
    qsvm_inference_time
)


# ========================================
# 6. SAVE QUANTUM KERNEL MATRICES
# ========================================

np.save(
    KERNEL_DIR / "train_quantum_kernel.npy",
    qsvm.train_kernel
)

np.save(
    KERNEL_DIR / "validation_quantum_kernel.npy",
    val_kernel
)

# Save portable classifier bundle.
# Reconstruct quantum feature map during inference.

joblib.dump({

    "classifier": qsvm.classifier,

    "X_train": X_train,

    "feature_columns": FEATURE_COLUMNS,

    "num_qubits": NUM_QUBITS,

    "reps": REPS,

    "entanglement": "linear",

    "kernel_type": "fidelity_statevector",

    "C": 1.0,

    "seed": SEED,

    "threshold": THRESHOLD,

    "research_only": True

}, MODEL_DIR / "cardiovascular_qsvm.joblib")

print("\nQSVM saved successfully.")


# ========================================
# 7. TRAIN MATCHED CLASSICAL SVM
# ========================================

print("\n" + "=" * 50)
print("TRAINING MATCHED CLASSICAL SVM")
print("=" * 50)

classical_svm = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale",
    probability=True,
    random_state=SEED
)

start = time.perf_counter()

classical_svm.fit(
    X_train,
    y_train
)

classical_training_time = (
    time.perf_counter() - start
)

start = time.perf_counter()

classical_probabilities = (
    classical_svm.predict_proba(
        X_val
    )[:, 1]
)

classical_inference_time = (
    time.perf_counter() - start
)

classical_metrics = evaluate(
    "matched_classical_svm",
    y_val,
    classical_probabilities,
    classical_training_time,
    classical_inference_time
)

joblib.dump(
    classical_svm,
    MODEL_DIR / "matched_classical_svm.joblib"
)


# ========================================
# 8. SAVE MODEL COMPARISON
# ========================================

results = pd.DataFrame([
    qsvm_metrics,
    classical_metrics
])

results.to_csv(
    RESULT_DIR / "qsvm_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")

print(
    results[[
        "model",
        "accuracy",
        "sensitivity",
        "specificity",
        "f1_score",
        "roc_auc",
        "training_time_seconds"
    ]].to_string(index=False)
)


# ========================================
# 9. COMBINED ROC CURVE
# ========================================

plt.figure(figsize=(8, 6))

for name, probabilities in [

    ("Quantum SVM", qsvm_probabilities),

    ("Classical RBF SVM", classical_probabilities)

]:

    fpr, tpr, _ = roc_curve(
        y_val,
        probabilities
    )

    auc = roc_auc_score(
        y_val,
        probabilities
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
plt.title("Cardiovascular QSVM vs Classical SVM")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "roc_comparison.png",
    dpi=300
)

plt.close()


# ========================================
# 10. QUANTUM KERNEL HEATMAP
# ========================================

plt.figure(figsize=(8, 7))

plt.imshow(
    qsvm.train_kernel,
    cmap="viridis",
    vmin=0,
    vmax=1
)

plt.colorbar(label="Quantum Fidelity")

plt.xlabel("Training sample")
plt.ylabel("Training sample")

plt.title(
    "Cardiovascular Quantum Kernel Matrix"
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "quantum_kernel_heatmap.png",
    dpi=300
)

plt.close()


# ========================================
# 11. METRIC COMPARISON GRAPH
# ========================================

ax = results.set_index("model")[[

    "accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "f1_score",
    "roc_auc"

]].plot(
    kind="bar",
    figsize=(12, 6),
    rot=0
)

ax.set_ylim(0, 1)

ax.set_ylabel("Validation Score")

ax.set_title(
    "Quantum vs Classical SVM Performance"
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
# 12. SAVE EXPERIMENT METADATA
# ========================================

metadata = {

    "experiment": "Cardiovascular QSVM",

    "num_qubits": NUM_QUBITS,

    "feature_map": "ZZFeatureMap",

    "repetitions": REPS,

    "entanglement": "linear",

    "execution": "Exact statevector simulation",

    "shots": None,

    "feature_columns": FEATURE_COLUMNS,

    "train_samples": len(X_train),

    "validation_samples": len(X_val),

    "sampling": "Stratified",

    "random_seed": SEED,

    "train_kernel_shape": list(
        qsvm.train_kernel.shape
    ),

    "validation_kernel_shape": list(
        val_kernel.shape
    ),

    "matched_classical_baseline": True,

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

print("\nQSVM experiment completed successfully.")

print("Models saved to:", MODEL_DIR)

print("Results saved to:", RESULT_DIR)
