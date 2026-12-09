
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import t, ttest_rel


ROOT = Path(__file__).resolve().parents[2]

RESULT_DIR = (
    ROOT / "research" / "results" / "benchmarking"
)

FIGURE_DIR = RESULT_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    RESULT_DIR / "repeated_runs.csv"
)

MODELS = ["Classical DNN", "Hybrid QNN"]

METRICS = [
    "accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "f1_score",
    "mcc",
    "roc_auc",
    "training_time_seconds"
]


# ----------------------------------------
# 1. VALIDATE EXPERIMENT DATA
# ----------------------------------------

if df.duplicated(["model", "seed"]).any():
    raise ValueError(
        "Duplicate model/seed combinations found"
    )

seeds_by_model = {
    model: set(
        df.loc[df["model"] == model, "seed"]
    )
    for model in MODELS
}

if (
    not seeds_by_model[MODELS[0]]
    or seeds_by_model[MODELS[0]]
    != seeds_by_model[MODELS[1]]
):
    raise ValueError(
        "Models must have matching seed sets"
    )


# ----------------------------------------
# 2. MEAN AND STANDARD DEVIATION
# ----------------------------------------

summary = (
    df.groupby("model")[METRICS]
    .agg(["mean", "std"])
)

summary.to_csv(
    RESULT_DIR / "summary_statistics.csv"
)

print("\n========== SUMMARY ==========")
print(summary.to_string())


# ----------------------------------------
# 3. PAIRED STATISTICAL ANALYSIS
# ----------------------------------------

statistical_rows = []

for metric in METRICS:

    paired = df.pivot(
        index="seed",
        columns="model",
        values=metric
    ).dropna()

    classical = paired["Classical DNN"].to_numpy()
    hybrid = paired["Hybrid QNN"].to_numpy()

    differences = hybrid - classical

    n = len(differences)

    mean_difference = float(
        np.mean(differences)
    )

    if n < 2:
        raise ValueError(
            "At least two paired runs are required"
        )

    std_difference = float(
        np.std(differences, ddof=1)
    )

    if np.isclose(std_difference, 0):
        # No sampling variation in the observed
        # differences: do not invent a p-value.
        p_value = np.nan
        ci_lower = mean_difference
        ci_upper = mean_difference

    else:
        standard_error = (
            std_difference / np.sqrt(n)
        )

        critical_value = t.ppf(
            0.975, df=n - 1
        )

        margin = (
            critical_value * standard_error
        )

        ci_lower = (
            mean_difference - margin
        )

        ci_upper = (
            mean_difference + margin
        )

        _, p_value = ttest_rel(
            hybrid, classical
        )

    statistical_rows.append({
        "metric": metric,
        "paired_runs": n,
        "mean_difference_hybrid_minus_dnn":
            mean_difference,
        "ci_95_lower": ci_lower,
        "ci_95_upper": ci_upper,
        "paired_t_test_p_value": p_value
    })


statistics = pd.DataFrame(
    statistical_rows
)

statistics.to_csv(
    RESULT_DIR / "paired_statistics.csv",
    index=False
)

print("\n========== PAIRED ANALYSIS ==========")
print(statistics.to_string(index=False))


# ----------------------------------------
# 4. PLOT SEED-WISE ACCURACY
# ----------------------------------------

accuracy_df = df.pivot(
    index="seed",
    columns="model",
    values="accuracy"
)

ax = accuracy_df.plot(
    marker="o",
    figsize=(9, 5)
)

ax.set_title(
    "Validation Accuracy Across Random Seeds"
)
ax.set_xlabel("Random Seed")
ax.set_ylabel("Accuracy")
ax.set_ylim(0, 1)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "accuracy_across_seeds.png",
    dpi=300
)
plt.close()


# ----------------------------------------
# 5. PLOT PERFORMANCE VARIABILITY
# ----------------------------------------

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

for ax, metric in zip(
    axes,
    ["accuracy", "sensitivity"]
):

    values = [
        df.loc[
            df["model"] == model,
            metric
        ].to_numpy()
        for model in MODELS
    ]

    ax.boxplot(
        values,
        tick_labels=MODELS
    )

    ax.set_title(
        f"{metric.title()} Across Seeds"
    )
    ax.set_ylabel(metric.title())
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "performance_variability.png",
    dpi=300
)
plt.close()


# ----------------------------------------
# 6. PLOT TRAINING TIME
# ----------------------------------------

time_summary = df.groupby("model")[
    "training_time_seconds"
].agg(["mean", "std"])

ax = time_summary["mean"].plot(
    kind="bar",
    yerr=time_summary["std"],
    capsize=5,
    figsize=(8, 5),
    rot=0
)

ax.set_title(
    "Mean Training Time Across Seeds"
)
ax.set_ylabel("Training Time (seconds)")
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    FIGURE_DIR / "training_time_comparison.png",
    dpi=300
)
plt.close()

print("\nStatistical analysis completed.")
print("Results saved to:", RESULT_DIR)
