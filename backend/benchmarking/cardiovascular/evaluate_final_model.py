
import json
import time

from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve
)

from sklearn.calibration import calibration_curve

from torch.utils.data import (
    TensorDataset,
    DataLoader
)

from run_repeated_experiments import (
    sha256,
    save_json,
    create_model,
    evaluate,
    calculate_metrics
)


# ========================================
# 1. CONFIGURATION
# ========================================

ROOT = Path(__file__).resolve().parents[3]

FINAL_DIR = (
    ROOT / "artifacts"
    / "cardiovascular" / "final_model"
)

DATA_DIR = (
    ROOT / "datasets" / "processed"
    / "cardiovascular" / "classical"
)

BENCHMARK_DIR = (
    ROOT / "research" / "results"
    / "cardiovascular" / "benchmarking"
)

RESULT_DIR = (
    ROOT / "research" / "results"
    / "cardiovascular" / "final_evaluation"
)

FIGURE_DIR = RESULT_DIR / "figures"

MANIFEST_PATH = (
    FINAL_DIR / "selection_manifest.json"
)

CHECKPOINT_PATH = (
    FINAL_DIR / "selected_model.pth"
)

TEST_PATH = DATA_DIR / "cardio_test.csv"

LOCK_PATH = (
    RESULT_DIR / "evaluation_started.json"
)

COMPLETION_PATH = (
    RESULT_DIR / "evaluation_completed.json"
)

TARGET = "cardio"
BATCH_SIZE = 128
THRESHOLD = 0.5

BOOTSTRAP_METRICS = [

    "accuracy",

    "precision",

    "sensitivity",

    "specificity",

    "f1_score",

    "roc_auc",

    "average_precision",

    "mcc",

    "brier_score"
]

for directory in [
    RESULT_DIR,
    FIGURE_DIR
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# ========================================
# 2. PREVENT REPEATED TEST EVALUATION
# ========================================

if (
    LOCK_PATH.exists()
    or COMPLETION_PATH.exists()
):

    raise RuntimeError(

        "Final test evaluation has already started "
        "or completed. Inspect the existing results. "

        "Do not repeatedly evaluate or tune "
        "the model using the test dataset."
    )


# ========================================
# 3. LOAD AND VERIFY FROZEN MANIFEST
# ========================================

with open(

    MANIFEST_PATH,

    encoding="utf-8"

) as file:

    manifest = json.load(file)

if manifest["selection_status"] != "frozen":

    raise RuntimeError(
        "Model must be frozen before testing"
    )

if manifest["test_set_used_at_selection"]:

    raise RuntimeError(
        "Test data was used during selection"
    )

if manifest["classification_threshold"] != THRESHOLD:

    raise RuntimeError(
        "Classification threshold changed"
    )

if sha256(CHECKPOINT_PATH) != manifest[
    "checkpoint_sha256"
]:

    raise RuntimeError(
        "Frozen checkpoint integrity failed"
    )

if sha256(
    ROOT / manifest["preprocessor"]
) != manifest["preprocessor_sha256"]:

    raise RuntimeError(
        "Preprocessing artefact changed"
    )

if sha256(
    BENCHMARK_DIR / "experiment_config.json"
) != manifest["benchmark_config_sha256"]:

    raise RuntimeError(
        "Benchmark configuration changed"
    )


# ========================================
# 4. VERIFY MODEL SOURCE FILES
# ========================================

source_paths = {

    "dnn": (
        ROOT / "backend" / "ml"
        / "cardiovascular"
        / "classical_dnn.py"
    ),

    "hybrid": (
        ROOT / "backend" / "quantum_ml"
        / "cardiovascular"
        / "hybrid_model.py"
    ),

    "qnn": (
        ROOT / "backend" / "quantum_ml"
        / "cardiovascular"
        / "qnn_model.py"
    ),

    "benchmark_script": (
        ROOT / "backend" / "benchmarking"
        / "cardiovascular"
        / "run_repeated_experiments.py"
    )
}

for name, path in source_paths.items():

    if sha256(path) != manifest[
        "source_hashes"
    ][name]:

        raise RuntimeError(
            f"Model source changed: {name}"
        )

for package, expected in manifest[
    "versions"
].items():

    if version(package) != expected:

        raise RuntimeError(
            f"Package version changed: {package}"
        )

for filename, hash_key in [

    ("cardio_train.csv", "train_sha256"),

    ("cardio_validation.csv", "validation_sha256")

]:

    if sha256(
        DATA_DIR / filename
    ) != manifest[hash_key]:

        raise RuntimeError(
            f"Dataset changed: {filename}"
        )

print("Frozen model integrity verified.")


# ========================================
# 5. RECONSTRUCT FINAL MODEL
# ========================================

torch.set_num_threads(2)

torch.set_num_interop_threads(1)

torch.use_deterministic_algorithms(True)

checkpoint = torch.load(

    CHECKPOINT_PATH,

    map_location="cpu",

    weights_only=True
)

if (
    checkpoint["model_name"] != manifest["model"]

    or checkpoint["seed"] != manifest["seed"]

    or checkpoint["feature_columns"]
    != manifest["feature_columns"]

    or checkpoint["classification_threshold"]
    != THRESHOLD

    or checkpoint["train_sha256"]
    != manifest["train_sha256"]

    or checkpoint["validation_sha256"]
    != manifest["validation_sha256"]
):

    raise RuntimeError(
        "Checkpoint metadata mismatch"
    )

model = create_model(

    manifest["model"],

    manifest["seed"]
)

model.load_state_dict(

    checkpoint["model_state_dict"]
)

model.eval()

parameter_count = sum(

    p.numel()

    for p in model.parameters()
)

if parameter_count != manifest[
    "parameter_count"
]:

    raise RuntimeError(
        "Model parameter count mismatch"
    )

print("\nSelected model:", manifest["model"])

print("Selected seed:", manifest["seed"])

print("Parameters:", parameter_count)


# ========================================
# 6. CREATE EVALUATION LOCK
# ========================================

if not TEST_PATH.is_file():

    raise FileNotFoundError(TEST_PATH)

started = {

    "started_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "manifest_sha256": sha256(
        MANIFEST_PATH
    ),

    "checkpoint_sha256": sha256(
        CHECKPOINT_PATH
    ),

    "status": "started"
}

# Exclusive creation prevents two concurrent
# processes from starting final evaluation.

with LOCK_PATH.open(
    "x",
    encoding="utf-8"
) as file:

    json.dump(
        started,
        file,
        indent=4
    )


# ========================================
# 7. LOAD UNTOUCHED TEST DATASET
# ========================================

test_hash = sha256(TEST_PATH)

test_df = pd.read_csv(TEST_PATH)

feature_columns = [

    col for col in test_df.columns

    if col != TARGET
]

if feature_columns != manifest[
    "feature_columns"
]:

    raise ValueError(
        "Test feature order mismatch"
    )

if len(feature_columns) != 16:

    raise ValueError(
        "Expected 16 test features"
    )

if set(test_df[TARGET].unique()) != {0, 1}:

    raise ValueError(
        "Both binary target classes required"
    )

X_test = test_df[
    feature_columns
].to_numpy(dtype=np.float32)

y_test = test_df[
    TARGET
].to_numpy(dtype=np.float32)

if not np.isfinite(X_test).all():

    raise ValueError(
        "Non-finite test features detected"
    )

test_dataset = TensorDataset(

    torch.from_numpy(X_test),

    torch.from_numpy(y_test)
)

test_loader = DataLoader(

    test_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0
)

print("\nTest records:", len(X_test))

print("Positive records:", int(y_test.sum()))

print(

    "Negative records:",

    int((y_test == 0).sum())
)


# ========================================
# 8. FINAL TEST INFERENCE
# ========================================

criterion = nn.BCEWithLogitsLoss()

start = time.perf_counter()

test_loss, probabilities, actual = evaluate(

    model,

    test_loader,

    criterion
)

evaluation_time = (
    time.perf_counter() - start
)

if not np.isfinite(probabilities).all():

    raise RuntimeError(
        "Invalid predicted probabilities"
    )

if not np.all(

    (probabilities >= 0)

    & (probabilities <= 1)
):

    raise ValueError(
        "Probabilities outside valid range"
    )

predicted = (

    probabilities >= THRESHOLD

).astype(int)

metrics = calculate_metrics(

    actual,

    probabilities
)

metrics.update({

    "model": manifest["model"],

    "seed": manifest["seed"],

    "best_epoch": manifest["best_epoch"],

    "parameter_count": parameter_count,

    "quantum_parameters": manifest[
        "quantum_parameters"
    ],

    "test_samples": int(len(actual)),

    "positive_samples": int(actual.sum()),

    "negative_samples": int(
        (actual == 0).sum()
    ),

    "feature_count": len(feature_columns),

    "test_loss": float(test_loss),

    "threshold": THRESHOLD,

    "test_evaluation_seconds": (
        evaluation_time
    ),

    "test_sha256": test_hash,

    "checkpoint_sha256": sha256(
        CHECKPOINT_PATH
    ),

    "test_set_used": True,

    "research_only": True
})

save_json(

    metrics,

    RESULT_DIR / "test_metrics.json"
)


# ========================================
# 9. SAVE FROZEN TEST PREDICTIONS
# ========================================

prediction_df = pd.DataFrame({

    "sample_index": np.arange(
        len(actual)
    ),

    "actual": actual,

    "predicted": predicted,

    "positive_probability": probabilities
})

prediction_df.to_csv(

    RESULT_DIR / "test_predictions.csv",

    index=False
)

print("\nTest predictions saved.")

print(

    "Test ROC-AUC:",

    round(metrics["roc_auc"], 4)
)


# ========================================
# 10. STRATIFIED BOOTSTRAP
# ========================================

N_BOOTSTRAP = manifest[
    "bootstrap_resamples"
]

BOOTSTRAP_SEED = manifest[
    "bootstrap_seed"
]

CONFIDENCE_LEVEL = manifest[
    "bootstrap_confidence_level"
]

rng = np.random.default_rng(
    BOOTSTRAP_SEED
)

negative_indices = np.flatnonzero(
    actual == 0
)

positive_indices = np.flatnonzero(
    actual == 1
)

bootstrap_rows = []

print("\nStarting bootstrap analysis...")

for i in range(N_BOOTSTRAP):

    # Resample each class independently.
    negative_sample = rng.choice(

        negative_indices,

        size=len(negative_indices),

        replace=True
    )

    positive_sample = rng.choice(

        positive_indices,

        size=len(positive_indices),

        replace=True
    )

    indices = np.concatenate([

        negative_sample,

        positive_sample
    ])

    sample_metrics = calculate_metrics(

        actual[indices],

        probabilities[indices]
    )

    row = {
        "iteration": i + 1
    }

    for metric in BOOTSTRAP_METRICS:

        row[metric] = sample_metrics[
            metric
        ]

    bootstrap_rows.append(row)

    if (
        (i + 1) % 200 == 0
        or i + 1 == N_BOOTSTRAP
    ):

        print(

            f"Bootstrap: {i + 1}/"
            f"{N_BOOTSTRAP}",

            flush=True
        )

bootstrap_df = pd.DataFrame(
    bootstrap_rows
)

bootstrap_df.to_csv(

    RESULT_DIR / "bootstrap_results.csv",

    index=False
)


# ========================================
# 11. CONFIDENCE INTERVALS
# ========================================

alpha = 1 - CONFIDENCE_LEVEL

interval_rows = []

for metric in BOOTSTRAP_METRICS:

    values = bootstrap_df[
        metric
    ].to_numpy()

    lower = np.quantile(

        values,

        alpha / 2
    )

    upper = np.quantile(

        values,

        1 - alpha / 2
    )

    interval_rows.append({

        "metric": metric,

        "test_value": float(
            metrics[metric]
        ),

        "bootstrap_mean": float(
            values.mean()
        ),

        "bootstrap_std": float(
            values.std(ddof=1)
        ),

        "ci95_lower": float(lower),

        "ci95_upper": float(upper),

        "resamples": N_BOOTSTRAP
    })

intervals = pd.DataFrame(
    interval_rows
)

intervals.to_csv(

    RESULT_DIR / "confidence_intervals.csv",

    index=False
)

print("\nBootstrap analysis completed.")


# ========================================
# 12. FINAL CONFUSION MATRIX
# ========================================

cm = confusion_matrix(

    actual,

    predicted,

    labels=[0, 1]
)

fig, ax = plt.subplots(
    figsize=(6, 5)
)

ConfusionMatrixDisplay(

    confusion_matrix=cm,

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
    "Final Cardiovascular Test Confusion Matrix"
)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR / "confusion_matrix.png",

    dpi=300
)

plt.close(fig)


# ========================================
# 13. FINAL ROC CURVE
# ========================================

fpr, tpr, _ = roc_curve(

    actual,

    probabilities
)

auc_interval = intervals.loc[

    intervals["metric"] == "roc_auc"

].iloc[0]

fig, ax = plt.subplots(
    figsize=(8, 6)
)

ax.plot(

    fpr,

    tpr,

    label=(

        f"AUC = {metrics['roc_auc']:.4f}\n"

        f"95% CI: "
        f"{auc_interval['ci95_lower']:.4f} - "
        f"{auc_interval['ci95_upper']:.4f}"
    )
)

ax.plot(

    [0, 1],

    [0, 1],

    linestyle="--",

    label="Random classifier"
)

ax.set_xlabel(
    "False Positive Rate"
)

ax.set_ylabel(
    "True Positive Rate"
)

ax.set_title(
    "Final Cardiovascular Test ROC Curve"
)

ax.legend()

ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR / "roc_curve.png",

    dpi=300
)

plt.close(fig)


# ========================================
# 14. PRECISION-RECALL CURVE
# ========================================

precision, recall, _ = (
    precision_recall_curve(

        actual,

        probabilities
    )
)

fig, ax = plt.subplots(
    figsize=(8, 6)
)

ax.plot(

    recall,

    precision,

    label=(

        f"AP = "
        f"{metrics['average_precision']:.4f}"
    )
)

ax.axhline(

    actual.mean(),

    linestyle="--",

    label="Positive class prevalence"
)

ax.set_xlabel("Recall")

ax.set_ylabel("Precision")

ax.set_title(
    "Final Cardiovascular Precision-Recall Curve"
)

ax.legend()

ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR / "precision_recall_curve.png",

    dpi=300
)

plt.close(fig)


# ========================================
# 15. PROBABILITY CALIBRATION PLOT
# ========================================

observed_fraction, mean_probability = (
    calibration_curve(

        actual,

        probabilities,

        n_bins=10,

        strategy="quantile"
    )
)

fig, ax = plt.subplots(
    figsize=(7, 6)
)

ax.plot(

    mean_probability,

    observed_fraction,

    marker="o",

    label="Selected model"
)

ax.plot(

    [0, 1],

    [0, 1],

    linestyle="--",

    label="Perfect calibration"
)

ax.set_xlabel(
    "Mean predicted probability"
)

ax.set_ylabel(
    "Observed positive fraction"
)

ax.set_title(

    "Test Probability Calibration\n"

    f"Brier score = "
    f"{metrics['brier_score']:.4f}"
)

ax.legend()

ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR / "calibration_curve.png",

    dpi=300
)

plt.close(fig)


# ========================================
# 16. BOOTSTRAP ROC-AUC DISTRIBUTION
# ========================================

fig, ax = plt.subplots(
    figsize=(8, 5)
)

ax.hist(

    bootstrap_df["roc_auc"],

    bins=35,

    edgecolor="white"
)

ax.axvline(

    metrics["roc_auc"],

    linestyle="-",

    label="Observed ROC-AUC"
)

ax.axvline(

    auc_interval["ci95_lower"],

    linestyle="--",

    label="95% lower bound"
)

ax.axvline(

    auc_interval["ci95_upper"],

    linestyle="--",

    label="95% upper bound"
)

ax.set_xlabel("Bootstrap ROC-AUC")

ax.set_ylabel("Frequency")

ax.set_title(
    "Bootstrap Distribution of Test ROC-AUC"
)

ax.legend()

fig.tight_layout()

fig.savefig(

    FIGURE_DIR / "bootstrap_roc_auc.png",

    dpi=300
)

plt.close(fig)


# ========================================
# 17. CONFIDENCE INTERVAL PLOT
# ========================================

plot_metrics = [

    "accuracy",

    "precision",

    "sensitivity",

    "specificity",

    "f1_score",

    "roc_auc",

    "average_precision"
]

plot_data = intervals.set_index(

    "metric"

).loc[plot_metrics]

positions = np.arange(
    len(plot_metrics)
)

fig, ax = plt.subplots(
    figsize=(9, 6)
)

# Draw confidence intervals separately
# from observed point estimates.

ax.hlines(

    positions,

    plot_data["ci95_lower"],

    plot_data["ci95_upper"],

    linewidth=2
)

ax.scatter(

    plot_data["test_value"],

    positions,

    zorder=3,

    label="Test estimate"
)

ax.set_yticks(positions)

ax.set_yticklabels(plot_metrics)

ax.set_xlabel("Metric score")

ax.set_title(
    "Final Test Metrics with 95% Bootstrap CIs"
)

ax.legend()

ax.grid(
    axis="x",
    alpha=0.3
)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR / "confidence_intervals.png",

    dpi=300
)

plt.close(fig)


# ========================================
# 18. VALIDATION VS TEST COMPARISON
# ========================================

comparison = pd.DataFrame({

    "metric": [

        "accuracy",

        "sensitivity",

        "f1_score",

        "roc_auc"
    ],

    "validation": [

        manifest[
            "selected_validation_accuracy"
        ],

        manifest[
            "selected_validation_sensitivity"
        ],

        manifest[
            "selected_validation_f1_score"
        ],

        manifest[
            "selected_validation_roc_auc"
        ]
    ],

    "test": [

        metrics["accuracy"],

        metrics["sensitivity"],

        metrics["f1_score"],

        metrics["roc_auc"]
    ]
})

comparison.to_csv(

    RESULT_DIR / "validation_vs_test.csv",

    index=False
)

ax = comparison.set_index(

    "metric"

).plot(

    kind="bar",

    figsize=(10, 5),

    rot=0
)

ax.set_ylim(0, 1)

ax.set_ylabel("Score")

ax.set_title(
    "Selected Model: Validation vs Test"
)

ax.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(

    FIGURE_DIR / "validation_vs_test.png",

    dpi=300
)

plt.close()


# ========================================
# 19. GENERATE FINAL RESEARCH REPORT
# ========================================

model_display = (

    "Classical Deep Neural Network"

    if manifest["model"] == "dnn"

    else "Hybrid Quantum-Classical Neural Network"
)

report = [

    "# QuantumMed AI",

    "## Cardiovascular Disease Prediction",

    "### Final Research Evaluation",

    "",

    "## 1. Research objective",

    (
        "Investigate the predictive performance "
        "of classical and hybrid quantum-classical "
        "neural networks for cardiovascular "
        "disease classification."
    ),

    "",

    "## 2. Experimental methodology",

    (
        "The dataset was divided into stratified "
        "training, validation and test partitions. "
        "Preprocessing was fitted on training data. "
        "Both neural-network architectures were "
        "trained using five paired random seeds "
        "under matched CPU and optimisation settings."
    ),

    "",

    "## 3. Validation benchmark",

    "",

    "| Model | Mean ROC-AUC | SD | Mean sensitivity |",

    "|---|---:|---:|---:|"
]

for row in manifest[
    "model_family_statistics"
]:

    report.append(

        f"| {row['model']} "

        f"| {row['mean_roc_auc']:.4f} "

        f"| {row['std_roc_auc']:.4f} "

        f"| {row['mean_sensitivity']:.4f} |"
    )

report.extend([

    "",

    "## 4. Final model selection",

    "",

    f"- Selected model: {model_display}",

    f"- Random seed: {manifest['seed']}",

    f"- Best epoch: {manifest['best_epoch']}",

    f"- Parameters: {parameter_count}",

    (
        "- Quantum parameters: "
        f"{manifest['quantum_parameters']}"
    ),

    f"- Classification threshold: {THRESHOLD}",

    (
        "- Selection criterion: mean validation "
        "ROC-AUC with predefined tie breakers."
    ),

    "",

    "## 5. Final test results",

    "",

    f"- Test samples: {len(actual)}",

    f"- Positive samples: {int(actual.sum())}",

    (
        "- Negative samples: "
        f"{int((actual == 0).sum())}"
    ),

    f"- Bootstrap resamples: {N_BOOTSTRAP}",

    "",

    "| Metric | Test score | 95% CI |",

    "|---|---:|---:|"
])

for _, row in intervals.iterrows():

    report.append(

        f"| {row['metric']} "

        f"| {row['test_value']:.4f} "

        f"| [{row['ci95_lower']:.4f}, "

        f"{row['ci95_upper']:.4f}] |"
    )

report.extend([

    "",

    "## 6. Confusion matrix",

    "",

    "| Actual / Predicted | Negative | Positive |",

    "|---|---:|---:|",

    (
        f"| Negative | "
        f"{metrics['true_negative']} | "
        f"{metrics['false_positive']} |"
    ),

    (
        f"| Positive | "
        f"{metrics['false_negative']} | "
        f"{metrics['true_positive']} |"
    ),

    "",

    "![Confusion matrix](figures/confusion_matrix.png)",

    "",

    "## 7. Discrimination performance",

    (
        f"The selected model achieved a test "
        f"ROC-AUC of {metrics['roc_auc']:.4f}, "
        f"with a 95% stratified bootstrap interval "
        f"of {auc_interval['ci95_lower']:.4f} to "
        f"{auc_interval['ci95_upper']:.4f}."
    ),

    "",

    "![ROC curve](figures/roc_curve.png)",

    "",

    "![PR curve](figures/precision_recall_curve.png)",

    "",

    "## 8. Probability performance",

    (
        f"The test Brier score was "
        f"{metrics['brier_score']:.4f}. "
        "This measures squared prediction error "
        "for the binary outcome."
    ),

    "",

    "![Calibration](figures/calibration_curve.png)",

    "",

    "## 9. Limitations",

    "",

    "- Quantum circuits were simulated on classical hardware.",

    "- Only five training seeds were evaluated.",

    "- Model selection was restricted to DNN and hybrid families.",

    "- Bootstrap intervals are conditional on the frozen model.",

    "- Stratified resampling fixes observed class proportions.",

    "- No independent external validation was conducted.",

    "- Dataset cleaning may affect the study population.",

    "- The target represents recorded disease status, not future events.",

    "- No clinical validity or quantum advantage has been established.",

    "",

    "## 10. Conclusion",

    (
        f"The {model_display} was selected using "
        "validation-based benchmarking and evaluated "
        "on a reserved test partition. The reported "
        "metrics describe performance on this dataset "
        "under the specified experimental conditions. "
        "Further external validation is required."
    ),

    "",

    "## 11. Reproducibility",

    f"- Checkpoint SHA-256: {sha256(CHECKPOINT_PATH)}",

    f"- Test dataset SHA-256: {test_hash}",

    f"- Bootstrap seed: {BOOTSTRAP_SEED}",

    "",

    "**Research and educational use only.**"
])

(RESULT_DIR / "final_research_report.md").write_text(

    "\n".join(report),

    encoding="utf-8"
)


# ========================================
# 20. MARK EVALUATION COMPLETE
# ========================================

save_json({

    "status": "completed",

    "completed_at": datetime.now(
        timezone.utc
    ).isoformat(),

    "model": manifest["model"],

    "seed": manifest["seed"],

    "test_sha256": test_hash,

    "checkpoint_sha256": sha256(
        CHECKPOINT_PATH
    ),

    "manifest_sha256": sha256(
        MANIFEST_PATH
    ),

    "predictions_sha256": sha256(
        RESULT_DIR / "test_predictions.csv"
    ),

    "metrics_sha256": sha256(
        RESULT_DIR / "test_metrics.json"
    ),

    "bootstrap_resamples": N_BOOTSTRAP

}, COMPLETION_PATH)


# ========================================
# 21. PRINT FINAL RESULTS
# ========================================

print("\n" + "=" * 60)

print("FINAL CARDIOVASCULAR TEST RESULTS")

print("=" * 60)

print("Model:", model_display)

print("Seed:", manifest["seed"])

print(

    intervals[[

        "metric",

        "test_value",

        "ci95_lower",

        "ci95_upper"

    ]].to_string(

        index=False,

        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nConfusion matrix:")

print(cm)

print("\nFinal test evaluation completed.")

print("Results:", RESULT_DIR)

print(

    "Research report:",

    RESULT_DIR / "final_research_report.md"
)
