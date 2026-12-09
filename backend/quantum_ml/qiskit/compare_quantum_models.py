
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]

RESULT_DIR = ROOT / "research" / "results" / "quantum"

QSVM_METRICS_FILE = (
    RESULT_DIR / "qsvm_metrics.json"
    if (RESULT_DIR / "qsvm_metrics.json").exists()
    else RESULT_DIR / "qsvm_validation_results.json"
)
VQC_METRICS_FILE = RESULT_DIR / "vqc" / "vqc_metrics.json"

QSVM_PREDICTIONS_FILE = (
    RESULT_DIR / "qsvm_predictions.csv"
    if (RESULT_DIR / "qsvm_predictions.csv").exists()
    else RESULT_DIR / "qsvm_validation_predictions.csv"
)
VQC_PREDICTIONS_FILE = RESULT_DIR / "vqc" / "vqc_predictions.csv"

OUTPUT_DIR = RESULT_DIR / "comparison"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD METRICS
# --------------------------------------------------

def load_metrics(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Metrics file not found: {file_path}"
        )

    with open(file_path, "r") as file:
        data = json.load(file)

    # Flatten nested metrics dictionary if present (e.g. QSVM validation results)
    if "metrics" in data and isinstance(data["metrics"], dict):
        merged = data["metrics"].copy()
        if "training_time_seconds" in data:
            merged["training_time_seconds"] = data["training_time_seconds"]
        return merged

    return data


qsvm_metrics = load_metrics(QSVM_METRICS_FILE)
vqc_metrics = load_metrics(VQC_METRICS_FILE)


# --------------------------------------------------
# 3. BUILD COMPARISON TABLE
# --------------------------------------------------

metric_keys = [
    "accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "f1_score",
    "roc_auc",
    "mcc",
    "training_time_seconds"
]

comparison_rows = []

for metric in metric_keys:

    comparison_rows.append({
        "metric": metric,
        "QSVM": qsvm_metrics.get(metric),
        "VQC": vqc_metrics.get(metric)
    })


comparison_df = pd.DataFrame(comparison_rows)

comparison_df.to_csv(
    OUTPUT_DIR / "quantum_model_comparison.csv",
    index=False
)

print("\n========== QUANTUM MODEL COMPARISON ==========")
print(comparison_df.to_string(index=False))


# --------------------------------------------------
# 4. PERFORMANCE METRICS CHART
# --------------------------------------------------

performance_metrics = [
    "accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "f1_score",
    "roc_auc",
    "mcc"
]

plot_df = comparison_df[
    comparison_df["metric"].isin(performance_metrics)
].copy()

plot_df["QSVM"] = pd.to_numeric(
    plot_df["QSVM"], errors="coerce"
)

plot_df["VQC"] = pd.to_numeric(
    plot_df["VQC"], errors="coerce"
)

plot_df = plot_df.set_index("metric")

ax = plot_df.plot(
    kind="bar",
    figsize=(12, 6),
    ylim=(-1, 1),
    rot=25
)

ax.set_title("QSVM vs VQC - Validation Performance")
ax.set_ylabel("Metric Score")
ax.set_xlabel("Evaluation Metric")
ax.legend(title="Quantum Model")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "quantum_performance_comparison.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 5. TRAINING TIME COMPARISON
# --------------------------------------------------

training_times = {
    "QSVM": qsvm_metrics.get("training_time_seconds"),
    "VQC": vqc_metrics.get("training_time_seconds")
}

training_times = {
    key: float(value)
    for key, value in training_times.items()
    if value is not None
}

if training_times:

    plt.figure(figsize=(7, 5))

    plt.bar(
        list(training_times.keys()),
        list(training_times.values())
    )

    plt.title("QSVM vs VQC - Training Time")
    plt.ylabel("Training Time (seconds)")
    plt.xlabel("Quantum Model")
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "quantum_training_time.png",
        dpi=300
    )

    plt.close()


# --------------------------------------------------
# 6. LOAD PREDICTIONS
# --------------------------------------------------

def load_predictions(file_path, model_name):

    if not file_path.exists():
        raise FileNotFoundError(
            f"{model_name} predictions not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = {"actual", "predicted"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"{model_name} prediction file must contain "
            "'actual' and 'predicted' columns."
        )

    return df


qsvm_predictions = load_predictions(
    QSVM_PREDICTIONS_FILE,
    "QSVM"
)

vqc_predictions = load_predictions(
    VQC_PREDICTIONS_FILE,
    "VQC"
)


# --------------------------------------------------
# 7. CHECK VALIDATION DATA CONSISTENCY
# --------------------------------------------------

if len(qsvm_predictions) != len(vqc_predictions):
    raise ValueError(
        "QSVM and VQC have different validation sample counts."
    )

if not np.array_equal(
    qsvm_predictions["actual"].to_numpy(),
    vqc_predictions["actual"].to_numpy()
):
    raise ValueError(
        "The actual validation labels differ between models. "
        "Check that both models used the same validation file "
        "and row order."
    )

y_true = qsvm_predictions["actual"].to_numpy()

qsvm_pred = qsvm_predictions["predicted"].to_numpy()
vqc_pred = vqc_predictions["predicted"].to_numpy()


# --------------------------------------------------
# 8. CONFUSION MATRICES
# --------------------------------------------------

class_labels = [0, 1]
class_names = ["Benign", "Malignant"]

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, predictions, model_name in [
    (axes[0], qsvm_pred, "QSVM"),
    (axes[1], vqc_pred, "VQC")
]:

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=class_labels
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(f"{model_name} Confusion Matrix")


plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "quantum_confusion_matrices.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 9. PREDICTION AGREEMENT
# --------------------------------------------------

agreement = float(
    np.mean(qsvm_pred == vqc_pred)
)

agreement_report = {
    "validation_samples": int(len(y_true)),
    "prediction_agreement": agreement,
    "prediction_agreement_percentage": agreement * 100,
    "qsvm_correct_predictions": int(
        np.sum(qsvm_pred == y_true)
    ),
    "vqc_correct_predictions": int(
        np.sum(vqc_pred == y_true)
    )
}

with open(
    OUTPUT_DIR / "prediction_agreement.json",
    "w"
) as file:

    json.dump(
        agreement_report,
        file,
        indent=4
    )


# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

print("\n========== PREDICTION AGREEMENT ==========")

for key, value in agreement_report.items():
    print(f"{key}: {value}")


print("\nComparison completed successfully.")

print("Output directory:", OUTPUT_DIR)
