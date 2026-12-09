
import hashlib
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
    brier_score_loss
)


# ---------------------------------------
# 1. PATH CONFIGURATION
# ---------------------------------------

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0, str(ROOT / "backend" / "baselines")
)

sys.path.insert(
    0,
    str(ROOT / "backend" / "quantum_ml" / "hybrid")
)

from classical_dnn import ClassicalDNN
from hybrid_model import HybridQuantumClassifier


FINAL_DIR = ROOT / "artifacts" / "final_model"

RESULT_DIR = (
    ROOT / "research" / "results"
    / "final_evaluation"
)

DATA_PATH = (
    ROOT / "datasets" / "processed"
    / "classical" / "wdbc_test.csv"
)

MANIFEST_PATH = (
    FINAL_DIR / "selection_manifest.json"
)

CHECKPOINT_PATH = (
    FINAL_DIR / "selected_model.pth"
)

METRICS_PATH = RESULT_DIR / "test_metrics.json"

# Guard against accidentally rerunning the
# final evaluation after seeing its results.
if METRICS_PATH.exists():
    raise FileExistsError(
        "Final test metrics already exist. "
        "Do not repeatedly evaluate or tune "
        "using the held-out test set."
    )

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------
# 2. LOAD FROZEN SELECTION
# ---------------------------------------

with open(
    MANIFEST_PATH,
    encoding="utf-8"
) as file:
    manifest = json.load(file)

if manifest["selection_status"] != "frozen":
    raise ValueError("Model selection is not frozen")

digest = hashlib.sha256(
    CHECKPOINT_PATH.read_bytes()
).hexdigest()

if digest != manifest["checkpoint_sha256"]:
    raise ValueError(
        "Checkpoint hash does not match manifest"
    )

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

if checkpoint["model_name"] != manifest["model"]:
    raise ValueError(
        "Checkpoint and manifest model mismatch"
    )

if int(checkpoint["seed"]) != int(
    manifest["seed"]
):
    raise ValueError(
        "Checkpoint and manifest seed mismatch"
    )

feature_columns = checkpoint["feature_columns"]

if len(feature_columns) != 30:
    raise ValueError("Expected 30 features")


# ---------------------------------------
# 3. LOAD HELD-OUT TEST DATA
# ---------------------------------------

df = pd.read_csv(DATA_PATH)

target = next(
    (
        col for col in [
            "diagnosis", "target", "label"
        ]
        if col in df.columns
    ),
    None
)

if target is None:
    raise ValueError("Test target column missing")

if any(
    col not in df.columns
    for col in feature_columns
):
    raise ValueError(
        "Test feature columns do not match checkpoint"
    )

X_test = df[feature_columns].to_numpy(
    dtype=np.float32
)

y_test = df[target].to_numpy(
    dtype=int
)

if not np.isfinite(X_test).all():
    raise ValueError("Non-finite test features")

if not set(np.unique(y_test)).issubset({0, 1}):
    raise ValueError("Invalid test labels")

if len(np.unique(y_test)) != 2:
    raise ValueError(
        "Both classes are required for this evaluation"
    )


# ---------------------------------------
# 4. RESTORE SELECTED MODEL
# ---------------------------------------

if manifest["model"] == "Classical DNN":

    model = ClassicalDNN(
        input_features=len(feature_columns)
    )

elif manifest["model"] == "Hybrid QNN":

    model = HybridQuantumClassifier(
        input_features=len(feature_columns),
        num_qubits=4,
        quantum_layers=2
    )

else:
    raise ValueError(
        "Unsupported selected model"
    )

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# ---------------------------------------
# 5. FINAL TEST PREDICTIONS
# ---------------------------------------

with torch.no_grad():

    X_tensor = torch.from_numpy(X_test)

    logits = model(X_tensor)

    probabilities = (
        torch.sigmoid(logits)
        .cpu()
        .numpy()
        .reshape(-1)
    )

threshold = float(
    manifest["classification_threshold"]
)

predictions = (
    probabilities >= threshold
).astype(int)


# ---------------------------------------
# 6. METRIC CALCULATION
# ---------------------------------------

def calculate_metrics(y_true, y_pred, y_prob):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    return {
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
            if tn + fp else 0
        ),
        "f1_score": float(
            f1_score(
                y_true, y_pred,
                zero_division=0
            )
        ),
        "mcc": float(
            matthews_corrcoef(y_true, y_pred)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, y_prob)
        ),
        "average_precision": float(
            average_precision_score(
                y_true, y_prob
            )
        ),
        "brier_score": float(
            brier_score_loss(
                y_true, y_prob
            )
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    }


metrics = calculate_metrics(
    y_test,
    predictions,
    probabilities
)


# ---------------------------------------
# 7. STRATIFIED BOOTSTRAP INTERVALS
# ---------------------------------------

BOOTSTRAP_SAMPLES = 2000
RNG = np.random.default_rng(42)

negative_idx = np.where(y_test == 0)[0]
positive_idx = np.where(y_test == 1)[0]

BOOTSTRAP_METRICS = [
    "accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "f1_score",
    "mcc",
    "roc_auc",
    "average_precision",
    "brier_score"
]

bootstrap_results = {
    key: []
    for key in BOOTSTRAP_METRICS
}

for _ in range(BOOTSTRAP_SAMPLES):

    sampled_negative = RNG.choice(
        negative_idx,
        size=len(negative_idx),
        replace=True
    )

    sampled_positive = RNG.choice(
        positive_idx,
        size=len(positive_idx),
        replace=True
    )

    sampled_idx = np.concatenate([
        sampled_negative,
        sampled_positive
    ])

    sampled_metrics = calculate_metrics(
        y_test[sampled_idx],
        predictions[sampled_idx],
        probabilities[sampled_idx]
    )

    for key in BOOTSTRAP_METRICS:
        bootstrap_results[key].append(
            sampled_metrics[key]
        )


confidence_intervals = {}

for key, values in bootstrap_results.items():

    lower, upper = np.percentile(
        values,
        [2.5, 97.5]
    )

    confidence_intervals[key] = {
        "lower": float(lower),
        "upper": float(upper)
    }


# ---------------------------------------
# 8. SAVE PREDICTIONS
# ---------------------------------------

pd.DataFrame({
    "sample_index": np.arange(len(y_test)),
    "actual": y_test,
    "predicted": predictions,
    "malignant_probability": probabilities
}).to_csv(
    RESULT_DIR / "test_predictions.csv",
    index=False
)


# ---------------------------------------
# 9. ROC CURVE
# ---------------------------------------

fpr, tpr, _ = roc_curve(
    y_test,
    probabilities
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {metrics['roc_auc']:.3f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Final Held-Out Test ROC Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "test_roc_curve.png",
    dpi=300
)

plt.close()


# ---------------------------------------
# 10. PRECISION-RECALL CURVE
# ---------------------------------------

precision, recall, _ = (
    precision_recall_curve(
        y_test,
        probabilities
    )
)

plt.figure(figsize=(8, 6))

plt.plot(
    recall,
    precision,
    label=(
        "Average precision = "
        f"{metrics['average_precision']:.3f}"
    )
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Final Held-Out Precision-Recall Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "test_pr_curve.png",
    dpi=300
)

plt.close()


# ---------------------------------------
# 11. CONFUSION MATRIX
# ---------------------------------------

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Benign", "Malignant"]
)

display.plot(
    cmap="Blues"
)

plt.title("Final Held-Out Test Confusion Matrix")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "test_confusion_matrix.png",
    dpi=300
)

plt.close()


# ---------------------------------------
# 12. FINAL REPORT
# ---------------------------------------

report = {
    "experiment": "WDBC final held-out evaluation",
    "selected_model": manifest["model"],
    "selected_seed": manifest["seed"],
    "test_samples": int(len(y_test)),
    "classification_threshold": threshold,
    "bootstrap_resamples": BOOTSTRAP_SAMPLES,
    "confidence_interval_method": (
        "95% stratified percentile bootstrap"
    ),
    "metrics": metrics,
    "confidence_intervals": confidence_intervals,
    "limitations": [
        "Single WDBC dataset",
        "Small held-out test sample",
        "No external clinical validation",
        "Validation-guided model development",
        "Research use only"
    ]
}

# Write the completion marker last.
with open(
    METRICS_PATH,
    "w",
    encoding="utf-8"
) as file:
    json.dump(report, file, indent=4)


print("\n========== FINAL TEST RESULTS ==========")

print("Selected model:", manifest["model"])
print("Test samples:", len(y_test))

for key in BOOTSTRAP_METRICS:

    ci = confidence_intervals[key]

    print(
        f"{key}: {metrics[key]:.4f} "
        f"(95% CI: {ci['lower']:.4f} "
        f"to {ci['upper']:.4f})"
    )

print("\nConfusion matrix:")
print(cm)

print("\nResults saved to:", RESULT_DIR)
