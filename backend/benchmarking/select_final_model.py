
import json
import shutil
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

BENCHMARK_DIR = (
    ROOT / "research" / "results" / "benchmarking"
)

FINAL_DIR = (
    ROOT / "artifacts" / "final_model"
)

FINAL_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_PATH = (
    BENCHMARK_DIR / "repeated_runs.csv"
)

MANIFEST_PATH = (
    FINAL_DIR / "selection_manifest.json"
)

CHECKPOINT_DEST = (
    FINAL_DIR / "selected_model.pth"
)

# Do not silently overwrite a frozen selection.
if MANIFEST_PATH.exists() or CHECKPOINT_DEST.exists():
    raise FileExistsError(
        "A final selection already exists. "
        "Do not reselect after inspecting test results."
    )

df = pd.read_csv(RESULTS_PATH)

REQUIRED = {
    "model", "seed", "roc_auc",
    "sensitivity", "f1_score"
}

if not REQUIRED.issubset(df.columns):
    raise ValueError(
        "Missing columns in repeated_runs.csv"
    )

MODELS = ["Classical DNN", "Hybrid QNN"]

if set(df["model"]) != set(MODELS):
    raise ValueError(
        "Expected exactly the two benchmark models"
    )

if df.duplicated(["model", "seed"]).any():
    raise ValueError("Duplicate model/seed runs")

seed_sets = [
    set(df.loc[df["model"] == model, "seed"])
    for model in MODELS
]

if (
    seed_sets[0] != seed_sets[1]
    or len(seed_sets[0]) != 5
):
    raise ValueError(
        "Expected five matching seeds per model"
    )

if df[list(REQUIRED - {"model", "seed"})].isna().any().any():
    raise ValueError(
        "Missing development metrics"
    )


# ---------------------------------------
# MODEL FAMILY SELECTION
# ---------------------------------------

summary = (
    df.groupby("model")[
        ["roc_auc", "sensitivity", "f1_score"]
    ]
    .mean()
    .reset_index()
)

summary = summary.sort_values(
    ["roc_auc", "sensitivity", "f1_score"],
    ascending=[False, False, False],
    kind="stable"
)

selected_name = str(
    summary.iloc[0]["model"]
)

print("Selected model family:", selected_name)


# ---------------------------------------
# CHECKPOINT SELECTION
# ---------------------------------------

family_runs = df[
    df["model"] == selected_name
].copy()

mean_auc = family_runs["roc_auc"].mean()

family_runs["distance_to_mean"] = (
    family_runs["roc_auc"] - mean_auc
).abs()

# Choose a representative run, not the
# highest-scoring individual seed.
family_runs = family_runs.sort_values(
    ["distance_to_mean", "seed"],
    ascending=[True, True]
)

selected_seed = int(
    family_runs.iloc[0]["seed"]
)

prefix = (
    "dnn"
    if selected_name == "Classical DNN"
    else "hybrid"
)

checkpoint_source = (
    BENCHMARK_DIR / "runs"
    / f"{prefix}_seed_{selected_seed}.pth"
)

if not checkpoint_source.exists():
    raise FileNotFoundError(checkpoint_source)


# ---------------------------------------
# FREEZE CHECKPOINT
# ---------------------------------------

shutil.copy2(
    checkpoint_source,
    CHECKPOINT_DEST
)

def sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


manifest = {
    "selection_status": "frozen",
    "model": selected_name,
    "seed": selected_seed,
    "selection_dataset": "WDBC validation",
    "selection_primary_metric": "mean roc_auc",
    "selection_tie_breakers": [
        "mean sensitivity",
        "mean f1_score"
    ],
    "checkpoint_rule": (
        "Run nearest to model-family mean ROC-AUC"
    ),
    "classification_threshold": 0.5,
    "checkpoint": "selected_model.pth",
    "checkpoint_sha256": sha256(
        CHECKPOINT_DEST
    ),
    "test_data_used_for_selection": False,
    "development_summary": (
        summary.to_dict(orient="records")
    )
}

with open(
    MANIFEST_PATH,
    "w",
    encoding="utf-8"
) as file:
    json.dump(manifest, file, indent=4)

print("Selected seed:", selected_seed)
print("Frozen checkpoint:", CHECKPOINT_DEST)
print("Manifest:", MANIFEST_PATH)
