
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)


# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

ROOT = Path(__file__).resolve().parents[3]

QUANTUM_DIR = (
    ROOT / "research" / "results" / "quantum"
)

PENNYLANE_DIR = (
    ROOT / "research" / "results" / "pennylane"
)

OUTPUT_DIR = PENNYLANE_DIR / "evaluation"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# -----------------------------------------
# 2. INPUT FILES
# -----------------------------------------

FILES = {
    "QSVM": (
        QUANTUM_DIR / "qsvm_predictions.csv"
        if (QUANTUM_DIR / "qsvm_predictions.csv").exists()
        else QUANTUM_DIR / "qsvm_validation_predictions.csv"
    ),
    "VQC": (
        QUANTUM_DIR / "vqc" / "vqc_predictions.csv"
    ),
    "PennyLane QNN": (
        PENNYLANE_DIR / "qnn_predictions.csv"
    )
}

HISTORY_FILE = (
    PENNYLANE_DIR / "qnn_training_history.csv"
)


# -----------------------------------------
# 3. LOAD PREDICTIONS
# -----------------------------------------

def load_predictions(path, model_name):

    if not path.exists():
        raise FileNotFoundError(
            f"{model_name} predictions missing: {path}"
        )

    df = pd.read_csv(path)

    required = {"actual", "predicted"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"{model_name} requires actual and "
            "predicted columns."
        )

    y_true = df["actual"].to_numpy(dtype=int)
    y_pred = df["predicted"].to_numpy(dtype=int)

    if not set(np.unique(y_true)).issubset({0, 1}):
        raise ValueError(
            f"{model_name}: invalid actual labels"
        )

    if not set(np.unique(y_pred)).issubset({0, 1}):
        raise ValueError(
            f"{model_name}: invalid predictions"
        )

    score_column = next(
        (
            col for col in [
                "malignant_probability",
                "malignant_score",
                "decision_score",
                "decision_function"
            ]
            if col in df.columns
        ),
        None
    )

    y_score = None

    if score_column is not None:
        y_score = df[score_column].to_numpy(
            dtype=float
        )

        if not np.isfinite(y_score).all():
            raise ValueError(
                f"{model_name}: invalid scores"
            )

    return {
        "actual": y_true,
        "predicted": y_pred,
        "score": y_score
    }


data = {
    name: load_predictions(path, name)
    for name, path in FILES.items()
}


# -----------------------------------------
# 4. VERIFY SAME VALIDATION SAMPLES
# -----------------------------------------

reference = data["PennyLane QNN"]["actual"]

for name, values in data.items():

    actual = values["actual"]

    if len(actual) != len(reference):
        raise ValueError(
            f"{name} has a different sample count. "
            "All models must use the same validation set."
        )

    if not np.array_equal(actual, reference):
        raise ValueError(
            f"{name} has different actual labels "
            "or row order."
        )

print(
    "Validation samples:",
    len(reference)
)

print(
    "All model label sequences match."
)


# -----------------------------------------
# 5. CALCULATE EVALUATION METRICS
# -----------------------------------------

def evaluate_model(values):

    y_true = values["actual"]
    y_pred = values["predicted"]
    y_score = values["score"]

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    result = {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true, y_pred,
                zero_division=0
            )
        ),
        "sensitivity": float(
            recall_score(
                y_true, y_pred,
                zero_division=0
            )
        ),
        "specificity": float(
            tn / (tn + fp)
            if (tn + fp) else 0
        ),
        "f1_score": float(
            f1_score(
                y_true, y_pred,
                zero_division=0
            )
        ),
        "mcc": float(
            matthews_corrcoef(
                y_true, y_pred
            )
        ),
        "roc_auc": None,
        "average_precision": None,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }

    if (
        y_score is not None
        and len(np.unique(y_true)) == 2
    ):

        result["roc_auc"] = float(
            roc_auc_score(
                y_true, y_score
            )
        )

        result["average_precision"] = float(
            average_precision_score(
                y_true, y_score
            )
        )

    return result


metrics = {
    name: evaluate_model(values)
    for name, values in data.items()
}


# -----------------------------------------
# 6. SAVE METRICS AND COMPARISON
# -----------------------------------------

with open(
    OUTPUT_DIR / "all_model_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)

comparison = pd.DataFrame.from_dict(
    metrics,
    orient="index"
)

comparison.index.name = "model"

comparison.to_csv(
    OUTPUT_DIR / "quantum_model_benchmark.csv"
)

print("\n========== MODEL BENCHMARK ==========")

print(
    comparison[
        [
            "accuracy",
            "sensitivity",
            "specificity",
            "f1_score",
            "mcc",
            "roc_auc",
            "average_precision"
        ]
    ].to_string()
)


# -----------------------------------------
# 7. QNN TRAINING CURVES
# -----------------------------------------

history = pd.read_csv(HISTORY_FILE)

required_history = {
    "epoch",
    "train_loss",
    "validation_loss",
    "validation_accuracy"
}

if not required_history.issubset(
    history.columns
):
    raise ValueError(
        "Training history has missing columns"
    )

plt.figure(figsize=(9, 5))

plt.plot(
    history["epoch"],
    history["train_loss"],
    label="Training loss"
)

plt.plot(
    history["epoch"],
    history["validation_loss"],
    label="Validation loss"
)

plt.title("PennyLane QNN Training History")
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "qnn_loss_curve.png",
    dpi=300
)
plt.close()


plt.figure(figsize=(9, 5))

plt.plot(
    history["epoch"],
    history["validation_accuracy"],
    marker="o"
)

plt.title("PennyLane QNN Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "qnn_accuracy_curve.png",
    dpi=300
)
plt.close()


# -----------------------------------------
# 8. CONFUSION MATRICES
# -----------------------------------------

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5)
)

for ax, (name, values) in zip(
    axes, data.items()
):

    cm = confusion_matrix(
        values["actual"],
        values["predicted"],
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "Benign",
            "Malignant"
        ]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(name)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "all_confusion_matrices.png",
    dpi=300
)

plt.close()


# -----------------------------------------
# 9. ROC CURVES
# -----------------------------------------

plt.figure(figsize=(9, 6))

roc_count = 0

for name, values in data.items():

    y_score = values["score"]

    if y_score is None:
        print(
            f"Skipping ROC for {name}: "
            "continuous scores unavailable."
        )
        continue

    fpr, tpr, _ = roc_curve(
        values["actual"],
        y_score
    )

    auc = metrics[name]["roc_auc"]

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC={auc:.3f})"
    )

    roc_count += 1

if roc_count:

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Quantum Model ROC Comparison")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "quantum_roc_curves.png",
        dpi=300
    )

plt.close()


# -----------------------------------------
# 10. PRECISION-RECALL CURVES
# -----------------------------------------

plt.figure(figsize=(9, 6))

pr_count = 0

for name, values in data.items():

    y_score = values["score"]

    if y_score is None:
        print(
            f"Skipping PR curve for {name}: "
            "continuous scores unavailable."
        )
        continue

    precision, recall, _ = (
        precision_recall_curve(
            values["actual"],
            y_score
        )
    )

    ap = metrics[name]["average_precision"]

    plt.plot(
        recall,
        precision,
        label=f"{name} (AP={ap:.3f})"
    )

    pr_count += 1

if pr_count:

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(
        "Quantum Model Precision-Recall Comparison"
    )
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "quantum_pr_curves.png",
        dpi=300
    )

plt.close()


# -----------------------------------------
# 11. METRIC COMPARISON CHART
# -----------------------------------------

plot_metrics = [
    "accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "f1_score"
]

ax = comparison[plot_metrics].T.plot(
    kind="bar",
    figsize=(12, 6),
    rot=25
)

ax.set_ylim(0, 1)
ax.set_title("Quantum Model Performance")
ax.set_ylabel("Validation Score")
ax.set_xlabel("Metric")
ax.legend(title="Model")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "model_performance_comparison.png",
    dpi=300
)

plt.close()


print("\nEvaluation completed successfully.")
print("Results saved to:", OUTPUT_DIR)
