
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ========================================
# 1. CONFIGURATION
# ========================================

ROOT = Path(__file__).resolve().parents[3]

RESULT_DIR = (

    ROOT / "research" / "results"

    / "cardiovascular" / "benchmarking"
)

RUNS_DIR = RESULT_DIR / "runs"

FIGURE_DIR = RESULT_DIR / "figures"

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SEEDS = [11, 22, 33, 44, 55]

MODELS = ["dnn", "hybrid"]

METRICS = [

    "accuracy",

    "precision",

    "sensitivity",

    "specificity",

    "f1_score",

    "roc_auc",

    "average_precision",

    "mcc",

    "brier_score",

    "validation_loss",

    "training_time_seconds",

    "inference_ms_per_sample"
]


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


# ========================================
# 2. LOAD AND VERIFY RESULTS
# ========================================

with open(

    RESULT_DIR / "experiment_config.json",

    encoding="utf-8"

) as file:

    config = json.load(file)

if (
    config["mode"] != "full"
    or config["seeds"] != SEEDS
    or config["test_set_used"]
):

    raise ValueError(
        "Invalid full benchmark configuration"
    )

results = pd.read_csv(

    RESULT_DIR / "repeated_runs.csv"
)

expected_pairs = {

    (model, seed)

    for model in MODELS

    for seed in SEEDS
}

actual_pairs = set(

    zip(
        results["model"],
        results["seed"]
    )
)

if (
    len(results) != 10
    or actual_pairs != expected_pairs
    or results.duplicated(
        ["model", "seed"]
    ).any()
):

    raise ValueError(
        "Exactly ten unique runs are required"
    )

if not np.isfinite(
    results[METRICS].to_numpy(dtype=float)
).all():

    raise ValueError(
        "Missing or non-finite metric values"
    )

if (
    results["train_samples"]
    != config["train_samples"]
).any():

    raise ValueError(
        "Training sample count mismatch"
    )

if (
    results["validation_samples"]
    != config["validation_samples"]
).any():

    raise ValueError(
        "Validation sample count mismatch"
    )


# ========================================
# 3. VERIFY PREDICTION ALIGNMENT
# ========================================

val_path = (

    ROOT / "datasets" / "processed"

    / "cardiovascular" / "classical"

    / "cardio_validation.csv"
)

if sha256(val_path) != config["validation_sha256"]:

    raise ValueError(
        "Validation dataset has changed"
    )

actual = pd.read_csv(val_path)[
    "cardio"
].to_numpy()

for model in MODELS:

    for seed in SEEDS:

        run_name = f"{model}_seed_{seed}"

        path = (
            RUNS_DIR / f"{run_name}_predictions.csv"
        )

        prediction_df = pd.read_csv(path)

        row = results.loc[

            (results["model"] == model)

            & (results["seed"] == seed)

        ].iloc[0]

        if sha256(path) != row[
            "predictions_sha256"
        ]:

            raise ValueError(
                f"Prediction file changed: {run_name}"
            )

        checkpoint_path = (
            RUNS_DIR / f"{run_name}.pth"
        )

        if sha256(checkpoint_path) != row[
            "checkpoint_sha256"
        ]:

            raise ValueError(
                f"Checkpoint changed: {run_name}"
            )

        if not np.array_equal(

            prediction_df["sample_index"].to_numpy(),

            np.arange(len(actual))
        ):

            raise ValueError(
                f"Prediction indices differ: {run_name}"
            )

        if not np.array_equal(

            prediction_df["actual"].to_numpy(),

            actual
        ):

            raise ValueError(
                f"Validation labels differ: {run_name}"
            )

print("All ten experiments verified.")


# ========================================
# 4. CONFIDENCE INTERVAL FUNCTION
# ========================================

def confidence_interval(values):

    values = np.asarray(
        values,
        dtype=float
    )

    n = len(values)

    mean = float(
        np.mean(values)
    )

    sd = float(
        np.std(values, ddof=1)
    )

    standard_error = sd / np.sqrt(n)

    critical_value = stats.t.ppf(

        0.975,

        df=n - 1
    )

    margin = (
        critical_value * standard_error
    )

    return (

        mean,

        sd,

        float(mean - margin),

        float(mean + margin)
    )


# ========================================
# 5. DESCRIPTIVE STATISTICS
# ========================================

summary_rows = []

for model in MODELS:

    subset = results[
        results["model"] == model
    ]

    for metric in METRICS:

        values = subset[
            metric
        ].to_numpy()

        mean, sd, lower, upper = (
            confidence_interval(values)
        )

        summary_rows.append({

            "model": model,

            "metric": metric,

            "runs": len(values),

            "mean": mean,

            "std": sd,

            "minimum": float(
                values.min()
            ),

            "maximum": float(
                values.max()
            ),

            "ci95_lower": lower,

            "ci95_upper": upper
        })

summary = pd.DataFrame(
    summary_rows
)

summary.to_csv(

    RESULT_DIR / "summary_statistics.csv",

    index=False
)


# ========================================
# 6. PAIRED STATISTICAL ANALYSIS
# ========================================

paired_rows = []

seed_differences = pd.DataFrame({

    "seed": SEEDS
})

for metric in METRICS:

    pivot = results.pivot(

        index="seed",

        columns="model",

        values=metric

    ).loc[SEEDS]

    dnn = pivot["dnn"].to_numpy()

    hybrid = pivot["hybrid"].to_numpy()

    differences = hybrid - dnn

    seed_differences[metric] = differences

    mean, sd, lower, upper = (
        confidence_interval(
            differences
        )
    )

    # Perform an exploratory paired test
    # only for the primary metric, ROC-AUC.
    p_value = None

    t_statistic = None

    if metric == "roc_auc" and sd > 0:

        test = stats.ttest_rel(
            hybrid,
            dnn
        )

        p_value = float(
            test.pvalue
        )

        t_statistic = float(
            test.statistic
        )

    lower_is_better = metric in [

        "brier_score",

        "validation_loss",

        "training_time_seconds",

        "inference_ms_per_sample"
    ]

    if sd == 0:

        interpretation = (
            "No observed seed variation; "
            "inferential interpretation limited"
        )

    elif lower > 0:

        interpretation = (

            "Favours DNN"

            if lower_is_better

            else "Favours Hybrid"
        )

    elif upper < 0:

        interpretation = (

            "Favours Hybrid"

            if lower_is_better

            else "Favours DNN"
        )

    else:

        interpretation = (
            "Interval includes zero"
        )

    paired_rows.append({

        "metric": metric,

        "paired_runs": len(SEEDS),

        "dnn_mean": float(
            dnn.mean()
        ),

        "hybrid_mean": float(
            hybrid.mean()
        ),

        "mean_difference_hybrid_minus_dnn": mean,

        "difference_std": sd,

        "ci95_lower": lower,

        "ci95_upper": upper,

        "t_statistic_exploratory": t_statistic,

        "p_value_exploratory": p_value,

        "interpretation": interpretation
    })

paired = pd.DataFrame(
    paired_rows
)

paired.to_csv(

    RESULT_DIR / "paired_statistics.csv",

    index=False
)

seed_differences.to_csv(

    RESULT_DIR / "seed_differences.csv",

    index=False
)


# ========================================
# 7. PUBLICATION-STYLE SUMMARY TABLE
# ========================================

selected_metrics = [

    "accuracy",

    "sensitivity",

    "specificity",

    "f1_score",

    "roc_auc",

    "average_precision",

    "mcc",

    "brier_score"
]

table = []

for metric in selected_metrics:

    row = {
        "metric": metric
    }

    for model in MODELS:

        value = summary.loc[

            (summary["model"] == model)

            & (summary["metric"] == metric)

        ].iloc[0]

        row[model] = (

            f"{value['mean']:.4f} "

            f"± {value['std']:.4f}"
        )

    table.append(row)

publication_table = pd.DataFrame(table)

publication_table.to_csv(

    RESULT_DIR / "publication_table.csv",

    index=False
)


# ========================================
# 8. PERFORMANCE COMPARISON GRAPH
# ========================================

plot_metrics = [

    "accuracy",

    "sensitivity",

    "specificity",

    "f1_score",

    "roc_auc"
]

x = np.arange(
    len(plot_metrics)
)

width = 0.35

fig, ax = plt.subplots(
    figsize=(12, 6)
)

for i, model in enumerate(MODELS):

    rows = summary.loc[

        summary["model"] == model

    ].set_index("metric").loc[plot_metrics]

    ax.bar(

        x + (i - 0.5) * width,

        rows["mean"],

        width,

        yerr=rows["std"],

        capsize=4,

        label=(
            "Classical DNN"
            if model == "dnn"
            else "Hybrid CQC"
        )
    )

ax.set_xticks(x)

ax.set_xticklabels(
    plot_metrics
)

ax.set_ylim(0, 1.05)

ax.set_ylabel("Mean validation score")

ax.set_title(
    "Cardiovascular Benchmark: Mean ± SD"
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.3
)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR / "performance_comparison.png",

    dpi=300
)

plt.close(fig)


# ========================================
# 9. PAIRED ROC-AUC PLOT
# ========================================

auc = results.pivot(

    index="seed",

    columns="model",

    values="roc_auc"

).loc[SEEDS]

fig, ax = plt.subplots(
    figsize=(8, 6)
)

for seed in SEEDS:

    ax.plot(

        [0, 1],

        [

            auc.loc[seed, "dnn"],

            auc.loc[seed, "hybrid"]
        ],

        marker="o",

        label=f"Seed {seed}"
    )

ax.set_xticks([0, 1])

ax.set_xticklabels([

    "Classical DNN",

    "Hybrid CQC"
])

ax.set_ylabel("Validation ROC-AUC")

ax.set_title(
    "Paired ROC-AUC Across Five Random Seeds"
)

ax.legend()

ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR / "paired_roc_auc.png",

    dpi=300
)

plt.close(fig)


# ========================================
# 10. PAIRED DIFFERENCE FOREST PLOT
# ========================================

plot_data = paired.set_index(
    "metric"
).loc[plot_metrics]

means = plot_data[
    "mean_difference_hybrid_minus_dnn"
].to_numpy() * 100

lower = plot_data[
    "ci95_lower"
].to_numpy() * 100

upper = plot_data[
    "ci95_upper"
].to_numpy() * 100

errors = np.vstack([

    np.maximum(0, means - lower),

    np.maximum(0, upper - means)
])

fig, ax = plt.subplots(
    figsize=(9, 6)
)

positions = np.arange(
    len(plot_metrics)
)

ax.errorbar(

    means,

    positions,

    xerr=errors,

    fmt="o",

    capsize=5
)

ax.axvline(
    0,
    linestyle="--"
)

ax.set_yticks(positions)

ax.set_yticklabels(plot_metrics)

ax.set_xlabel(
    "Hybrid minus DNN (percentage points)"
)

ax.set_title(
    "Mean Paired Differences with 95% t Intervals"
)

ax.grid(
    axis="x",
    alpha=0.3
)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR / "paired_confidence_intervals.png",

    dpi=300
)

plt.close(fig)


# ========================================
# 11. MODEL STABILITY PLOT
# ========================================

fig, ax = plt.subplots(
    figsize=(8, 6)
)

ax.boxplot([

    auc["dnn"].to_numpy(),

    auc["hybrid"].to_numpy()
])

ax.set_xticks([1, 2])

ax.set_xticklabels([

    "Classical DNN",

    "Hybrid CQC"
])

# Show every observed seed result.
for i, model in enumerate(MODELS):

    ax.scatter(

        np.full(len(SEEDS), i + 1),

        auc[model].to_numpy(),

        alpha=0.8
    )

ax.set_ylabel("Validation ROC-AUC")

ax.set_title(
    "Model Stability Across Random Seeds"
)

ax.grid(
    axis="y",
    alpha=0.3
)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR / "model_stability.png",

    dpi=300
)

plt.close(fig)


# ========================================
# 12. COMPUTATIONAL COST ANALYSIS
# ========================================

for metric, ylabel in [

    (
        "training_time_seconds",

        "Training time (seconds)"
    ),

    (
        "inference_ms_per_sample",

        "Inference time (ms per sample)"
    )
]:

    rows = summary.loc[

        summary["metric"] == metric

    ].set_index("model").loc[MODELS]

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.bar(

        ["Classical DNN", "Hybrid CQC"],

        rows["mean"],

        yerr=rows["std"],

        capsize=5
    )

    ax.set_ylabel(ylabel)

    ax.set_title(ylabel + " — Mean ± SD")

    ax.grid(
        axis="y",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(

        FIGURE_DIR / f"{metric}.png",

        dpi=300
    )

    plt.close(fig)


# ========================================
# 13. PRINT RESEARCH SUMMARY
# ========================================

print("\n" + "=" * 60)

print("CARDIOVASCULAR BENCHMARKING SUMMARY")

print("=" * 60)

print(

    publication_table.to_string(
        index=False
    )
)

primary = paired.loc[

    paired["metric"] == "roc_auc"

].iloc[0]

print("\nPRIMARY METRIC: ROC-AUC")

print(

    "DNN mean:",

    round(primary["dnn_mean"], 4)
)

print(

    "Hybrid mean:",

    round(primary["hybrid_mean"], 4)
)

print(

    "Paired difference:",

    round(
        primary[
            "mean_difference_hybrid_minus_dnn"
        ],
        4
    )
)

print(

    "95% paired CI:",

    round(primary["ci95_lower"], 4),

    "to",

    round(primary["ci95_upper"], 4)
)

print(

    "Exploratory paired p-value:",

    primary["p_value_exploratory"]
)

print(

    "Interpretation:",

    primary["interpretation"]
)

print(

    "\nThese results describe training-seed "

    "variability on a fixed validation dataset."
)

print("Final test set has not been used.")

print("\nStatistical analysis completed.")
