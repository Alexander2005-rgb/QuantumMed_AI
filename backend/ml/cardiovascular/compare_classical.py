
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[3]

RESULT_DIR = (
    ROOT / "research" / "results"
    / "cardiovascular" / "classical"
)

FIGURE_DIR = RESULT_DIR / "figures"
FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

results = pd.read_csv(
    RESULT_DIR / "classical_model_results.csv"
)

expected_models = {
    "logistic_regression",
    "random_forest",
    "svm",
    "xgboost"
}

if set(results["model"]) != expected_models:
    raise ValueError(
        "All four models must be trained "
        "before comparison"
    )

# ========================================
# 1. RANK MODELS BY VALIDATION ROC-AUC
# ========================================

ranking = results.sort_values(
    ["roc_auc", "sensitivity", "f1_score"],
    ascending=[False, False, False]
).reset_index(drop=True)

ranking.insert(
    0,
    "validation_rank",
    range(1, len(ranking) + 1)
)

ranking.to_csv(
    RESULT_DIR / "classical_model_ranking.csv",
    index=False
)

print("\nCLASSICAL MODEL COMPARISON")

display_columns = [
    "validation_rank",
    "model",
    "accuracy",
    "sensitivity",
    "specificity",
    "f1_score",
    "roc_auc",
    "training_time_seconds"
]

print(
    ranking[display_columns].to_string(
        index=False
    )
)


# ========================================
# 2. COMPARATIVE METRIC CHART
# ========================================

metrics = [
    "accuracy",
    "precision",
    "sensitivity",
    "specificity",
    "f1_score",
    "roc_auc"
]

plot_data = ranking.set_index("model")[
    metrics
]

ax = plot_data.plot(
    kind="bar",
    figsize=(13, 6),
    width=0.8
)

ax.set_title(
    "Cardiovascular Classical Model Comparison"
)
ax.set_ylabel("Validation Metric Score")
ax.set_xlabel("Model")
ax.set_ylim(0, 1)
ax.tick_params(
    axis="x",
    rotation=15
)
ax.grid(
    axis="y",
    alpha=0.3
)
ax.legend(
    loc="lower right",
    ncol=3
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "all_models_comparison.png",
    dpi=300
)

plt.close()


# ========================================
# 3. TRAINING TIME COMPARISON
# ========================================

ax = ranking.plot(
    x="model",
    y="training_time_seconds",
    kind="bar",
    legend=False,
    figsize=(9, 5),
    rot=15
)

ax.set_title(
    "Cardiovascular Model Training Time"
)
ax.set_ylabel("Seconds")
ax.set_xlabel("Model")
ax.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "training_time_comparison.png",
    dpi=300
)

plt.close()


# ========================================
# 4. PRINT VALIDATION LEADER
# ========================================

leader = ranking.iloc[0]

print("\nHighest validation ROC-AUC:")
print("Model:", leader["model"])
print(
    "ROC-AUC:",
    round(float(leader["roc_auc"]), 4)
)

print(
    "\nThis is a development-set ranking, "
    "not final test performance."
)

print("Comparison completed.")
