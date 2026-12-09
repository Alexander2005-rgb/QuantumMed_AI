
import json
from pathlib import Path

import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[3]

RESULT_DIR = (
    ROOT / "research" / "results"
    / "cardiovascular"
)

classical_results = pd.read_csv(

    RESULT_DIR / "classical"
    / "classical_model_results.csv"
)

with open(

    RESULT_DIR / "dnn"
    / "validation_metrics.json",

    encoding="utf-8"

) as file:

    dnn_metrics = json.load(file)

dnn_results = pd.DataFrame(
    [dnn_metrics]
)

combined = pd.concat(

    [classical_results, dnn_results],

    ignore_index=True
)

combined = combined.sort_values(

    ["roc_auc", "sensitivity", "f1_score"],

    ascending=[False, False, False]

).reset_index(drop=True)

combined.to_csv(

    RESULT_DIR / "all_classical_results.csv",

    index=False
)

columns = [

    "model",

    "accuracy",

    "precision",

    "sensitivity",

    "specificity",

    "f1_score",

    "roc_auc",

    "training_time_seconds"
]

print("\nALL CLASSICAL MODEL RESULTS")

print(

    combined[columns].to_string(

        index=False
    )
)

ax = combined.set_index("model")[

    [
        "accuracy",
        "sensitivity",
        "specificity",
        "f1_score",
        "roc_auc"
    ]

].plot(

    kind="bar",

    figsize=(13, 6),

    rot=15
)

ax.set_ylim(0, 1)

ax.set_ylabel("Validation Score")

ax.set_title(
    "Cardiovascular Classical ML and DNN Comparison"
)

ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(

    RESULT_DIR / "all_classical_comparison.png",

    dpi=300
)

plt.close()

print("\nHighest validation ROC-AUC:")

print(combined.iloc[0]["model"])

print("\nComparison completed.")
