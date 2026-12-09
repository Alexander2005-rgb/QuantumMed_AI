
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch


# ----------------------------------------
# 1. PROJECT PATHS
# ----------------------------------------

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


DATA_DIR = (
    ROOT / "datasets" / "processed" / "classical"
)

MODEL_DIR = ROOT / "artifacts" / "final_model"

RESULT_DIR = (
    ROOT / "research" / "results" / "explainability"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SEED = 42
BACKGROUND_SIZE = 12
EXPLANATION_SIZE = 3

np.random.seed(SEED)
torch.manual_seed(SEED)


# ----------------------------------------
# 2. LOAD FROZEN MODEL
# ----------------------------------------

manifest_path = (
    MODEL_DIR / "selection_manifest.json"
)

checkpoint_path = (
    MODEL_DIR / "selected_model.pth"
)

with open(
    manifest_path,
    encoding="utf-8"
) as file:
    manifest = json.load(file)

if manifest.get("selection_status") != "frozen":
    raise ValueError("Model selection is not frozen")

checkpoint_hash = hashlib.sha256(
    checkpoint_path.read_bytes()
).hexdigest()

if checkpoint_hash != manifest["checkpoint_sha256"]:
    raise ValueError("Checkpoint hash mismatch")

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

model_name = manifest["model"]

if checkpoint["model_name"] != model_name:
    raise ValueError("Model metadata mismatch")

feature_columns = checkpoint["feature_columns"]

if model_name == "Classical DNN":

    model = ClassicalDNN(
        input_features=len(feature_columns)
    )

elif model_name == "Hybrid QNN":

    model = HybridQuantumClassifier(
        input_features=len(feature_columns),
        num_qubits=4,
        quantum_layers=2
    )

else:
    raise ValueError(
        f"Unsupported model: {model_name}"
    )

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Loaded:", model_name)


# ----------------------------------------
# 3. LOAD PREPROCESSED DATA
# ----------------------------------------

def load_data(filename):

    df = pd.read_csv(
        DATA_DIR / filename
    )

    if any(
        col not in df.columns
        for col in feature_columns
    ):
        raise ValueError(
            "Missing required model features"
        )

    X = df[feature_columns].to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(X).all():
        raise ValueError(
            "Non-finite feature values"
        )

    return X


X_train = load_data("wdbc_train.csv")
X_val = load_data("wdbc_validation.csv")

if len(X_train) < BACKGROUND_SIZE:
    raise ValueError("Not enough background records")

if len(X_val) < EXPLANATION_SIZE:
    raise ValueError("Not enough validation records")


# ----------------------------------------
# 4. SELECT EXPLANATION SAMPLES
# ----------------------------------------

rng = np.random.default_rng(SEED)

background_indices = rng.choice(
    len(X_train),
    size=BACKGROUND_SIZE,
    replace=False
)

background = X_train[background_indices]

# Fixed, reproducible validation selection
explanation_indices = np.arange(
    EXPLANATION_SIZE
)

X_explain = X_val[explanation_indices]


# ----------------------------------------
# 5. MODEL PREDICTION WRAPPER
# ----------------------------------------

def predict_malignant_probability(X):

    X = np.asarray(
        X,
        dtype=np.float32
    )

    if X.ndim == 1:
        X = X.reshape(1, -1)

    if X.shape[1] != len(feature_columns):
        raise ValueError(
            "Incorrect input feature count"
        )

    outputs = []

    # Small batches limit quantum simulator load
    batch_size = 8

    with torch.no_grad():

        for start in range(
            0,
            len(X),
            batch_size
        ):

            batch = torch.from_numpy(
                X[start:start + batch_size]
            )

            logits = model(batch)

            probabilities = torch.sigmoid(
                logits
            )

            outputs.extend(
                probabilities.cpu()
                .numpy()
                .reshape(-1)
                .tolist()
            )

    return np.asarray(
        outputs,
        dtype=np.float64
    )


# ----------------------------------------
# 6. BUILD SHAP EXPLAINER
# ----------------------------------------

masker = shap.maskers.Independent(
    background,
    max_samples=BACKGROUND_SIZE
)

explainer = shap.Explainer(
    predict_malignant_probability,
    masker,
    algorithm="permutation",
    feature_names=feature_columns
)

print("Calculating SHAP explanations...")

# Minimum required for one permutation pass:
# 2 * number_of_features + 1
max_evals = 2 * len(feature_columns) + 1

explanations = explainer(
    X_explain,
    max_evals=max_evals
)

values = np.asarray(
    explanations.values
)

base_values = np.asarray(
    explanations.base_values
).reshape(-1)


# ----------------------------------------
# 7. GLOBAL FEATURE IMPORTANCE
# ----------------------------------------

mean_abs_shap = np.mean(
    np.abs(values),
    axis=0
)

importance_df = pd.DataFrame({
    "feature": feature_columns,
    "mean_absolute_shap": mean_abs_shap
})

importance_df = importance_df.sort_values(
    "mean_absolute_shap",
    ascending=False
)

importance_df.to_csv(
    RESULT_DIR / "global_feature_importance.csv",
    index=False
)


# ----------------------------------------
# 8. GLOBAL BAR CHART
# ----------------------------------------

top_features = importance_df.head(15)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["feature"][::-1],
    top_features["mean_absolute_shap"][::-1]
)

plt.xlabel(
    "Mean absolute SHAP contribution "
    "to predicted probability"
)

plt.title(
    "SHAP Feature Importance "
    "(Exploratory Validation Subset)"
)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "global_shap_importance.png",
    dpi=300
)

plt.close()


# ----------------------------------------
# 9. SHAP SUMMARY PLOT
# ----------------------------------------

shap.summary_plot(
    values,
    X_explain,
    feature_names=feature_columns,
    show=False,
    max_display=15
)

plt.title(
    "SHAP Summary - Validation Subset"
)

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ----------------------------------------
# 10. LOCAL EXPLANATIONS
# ----------------------------------------

probabilities = predict_malignant_probability(
    X_explain
)

local_records = []

for i in range(EXPLANATION_SIZE):

    explanation = shap.Explanation(
        values=values[i],
        base_values=float(base_values[i]),
        data=X_explain[i],
        feature_names=feature_columns
    )

    shap.plots.waterfall(
        explanation,
        max_display=15,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / f"waterfall_{i}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    feature_contributions = [
        {
            "feature": feature_columns[j],
            "standardised_value": float(
                X_explain[i, j]
            ),
            "shap_value": float(
                values[i, j]
            )
        }
        for j in range(len(feature_columns))
    ]

    feature_contributions.sort(
        key=lambda item: abs(
            item["shap_value"]
        ),
        reverse=True
    )

    local_records.append({
        "validation_row_index": int(
            explanation_indices[i]
        ),
        "predicted_malignant_probability": float(
            probabilities[i]
        ),
        "baseline_probability": float(
            base_values[i]
        ),
        "feature_contributions":
            feature_contributions
    })


# ----------------------------------------
# 11. VERIFY SHAP ADDITIVITY
# ----------------------------------------

reconstructed = (
    base_values + values.sum(axis=1)
)

max_additivity_error = float(
    np.max(
        np.abs(
            reconstructed - probabilities
        )
    )
)

print(
    "Maximum additivity error:",
    max_additivity_error
)


# ----------------------------------------
# 12. SAVE JSON RESULTS
# ----------------------------------------

report = {
    "model": model_name,
    "explanation_method": (
        "SHAP PermutationExplainer"
    ),
    "output_explained": (
        "Predicted malignant-class probability"
    ),
    "background_source": "Training split",
    "explanation_source": "Validation split",
    "background_samples": BACKGROUND_SIZE,
    "explained_samples": EXPLANATION_SIZE,
    "background_row_indices": (
        background_indices.tolist()
    ),
    "feature_count": len(feature_columns),
    "max_additivity_error":
        max_additivity_error,
    "limitations": [
        "Small exploratory explanation subset",
        "Correlated features may affect attribution",
        "SHAP does not establish causation",
        "Research use only"
    ],
    "local_explanations": local_records
}

with open(
    RESULT_DIR / "shap_explanations.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        report,
        file,
        indent=4
    )


print("\nSHAP evaluation completed.")
print("Results:", RESULT_DIR)
