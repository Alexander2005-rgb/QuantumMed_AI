
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)


ROOT = Path(__file__).resolve().parents[2]

DNN_DIR = ROOT / "research" / "results" / "classical_dnn"
HYBRID_DIR = ROOT / "research" / "results" / "hybrid"

OUT_DIR = ROOT / "research" / "results" / "dnn_vs_hybrid"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def read_json(path):
    with open(path, "r") as file:
        return json.load(file)


dnn_metrics = read_json(
    DNN_DIR / "dnn_metrics.json"
)

hybrid_metrics = read_json(
    HYBRID_DIR / "hybrid_metrics.json"
)

dnn_predictions = pd.read_csv(
    DNN_DIR / "dnn_predictions.csv"
)

hybrid_predictions = pd.read_csv(
    HYBRID_DIR / "hybrid_predictions.csv"
)


# -----------------------------------------
# VERIFY VALIDATION CONSISTENCY
# -----------------------------------------

if len(dnn_predictions) != len(hybrid_predictions):
    raise ValueError(
        "Models have different validation sample counts."
    )

if not np.array_equal(
    dnn_predictions["actual"].to_numpy(),
    hybrid_predictions["actual"].to_numpy()
):
    raise ValueError(
        "Validation labels or row order differ."
    )

# This checks label alignment, not patient identity.
# Both scripts must have loaded the same original CSV.


# -----------------------------------------
# COMPARISON TABLE
# -----------------------------------------

metrics = [
    "accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "f1_score",
    "mcc",
    "roc_auc",
    "training_time_seconds",
    "trainable_parameters"
]

rows = []

for metric in metrics:
    rows.append({
        "metric": metric,
        "Classical DNN": dnn_metrics.get(metric),
        "Hybrid QNN": hybrid_metrics.get(metric)
    })

comparison = pd.DataFrame(rows)

comparison.to_csv(
    OUT_DIR / "dnn_vs_hybrid.csv",
    index=False
)

print("\nDNN vs Hybrid QNN")
print(comparison.to_string(index=False))


# -----------------------------------------
# PERFORMANCE BAR CHART
# -----------------------------------------

performance_metrics = [
    "accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "f1_score"
]

plot_df = comparison[
    comparison["metric"].isin(performance_metrics)
].set_index("metric")

ax = plot_df.plot(
    kind="bar",
    figsize=(10, 6),
    rot=20
)

ax.set_ylim(0, 1)
ax.set_title("Classical DNN vs Hybrid QNN")
ax.set_ylabel("Validation Score")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    OUT_DIR / "performance_comparison.png",
    dpi=300
)
plt.close()


# -----------------------------------------
# ROC CURVES
# -----------------------------------------

plt.figure(figsize=(9, 6))

for name, df in [
    ("Classical DNN", dnn_predictions),
    ("Hybrid QNN", hybrid_predictions)
]:
    y_true = df["actual"].to_numpy()
    y_prob = df["malignant_probability"].to_numpy()

    fpr, tpr, _ = roc_curve(
        y_true,
        y_prob
    )

    auc = roc_auc_score(y_true, y_prob)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC={auc:.3f})"
    )

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    label="Random classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("DNN vs Hybrid QNN: ROC Curves")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(
    OUT_DIR / "roc_comparison.png",
    dpi=300
)
plt.close()


# -----------------------------------------
# CONFUSION MATRICES
# -----------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(11, 5)
)

for ax, (name, df) in zip(
    axes,
    [
        ("Classical DNN", dnn_predictions),
        ("Hybrid QNN", hybrid_predictions)
    ]
):
    cm = confusion_matrix(
        df["actual"],
        df["predicted"],
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Benign", "Malignant"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(name)

plt.tight_layout()
plt.savefig(
    OUT_DIR / "confusion_matrices.png",
    dpi=300
)
plt.close()

print("\nComparison completed.")
print("Files saved to:", OUT_DIR)
