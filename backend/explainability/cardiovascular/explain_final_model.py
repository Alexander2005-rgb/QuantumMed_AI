
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import shap
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from frozen_model import (
    FrozenCardiovascularModel,
    RAW_FEATURES,
    FEATURE_LABELS,
    ROOT,
    sha256
)

from backend.ml.cardiovascular.preprocessing import (
    load_dataset,
    clean_dataset,
    split_dataset
)


# ========================================
# 1. CONFIGURATION
# ========================================

RESULT_DIR = (
    ROOT / "research" / "results"
    / "cardiovascular" / "explainability"
)

FIGURE_DIR = RESULT_DIR / "figures"

DATA_DIR = (
    ROOT / "datasets" / "processed"
    / "cardiovascular" / "classical"
)

for directory in [RESULT_DIR, FIGURE_DIR]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

SEED = 42
BACKGROUND_SIZE = 16
EXPLANATION_SIZE = 32
LOCAL_EXAMPLES = 3

MAX_EVALS = (
    5 * (2 * len(RAW_FEATURES) + 1)
)

ADDITIVITY_TOLERANCE = 1e-4


# ========================================
# 2. RECONSTRUCT ORIGINAL PARTITIONS
# ========================================

def load_original_partitions(service):

    df = load_dataset()

    clean_df, _ = clean_dataset(df)

    # Reconstruct the original deterministic split.
    # The reserved partition is discarded.
    (
        X_train,
        X_val,
        _,
        y_train,
        y_val,
        _
    ) = split_dataset(clean_df)

    X_train = X_train[RAW_FEATURES].copy()

    X_val = X_val[RAW_FEATURES].copy()

    partitions = [

        (
            "train",
            X_train,
            y_train,
            "train_sha256"
        ),

        (
            "validation",
            X_val,
            y_val,
            "validation_sha256"
        )
    ]

    for name, X, y, hash_key in partitions:

        path = DATA_DIR / f"cardio_{name}.csv"

        if sha256(path) != service.manifest[hash_key]:

            raise RuntimeError(
                f"Frozen dataset changed: {name}"
            )

        saved = pd.read_csv(path)

        transformed = (
            service.preprocessor.transform(X)
        )

        expected = saved[
            service.feature_columns
        ].to_numpy()

        if transformed.shape != expected.shape:

            raise RuntimeError(
                f"Partition shape mismatch: {name}"
            )

        if not np.allclose(

            transformed,
            expected,
            rtol=1e-6,
            atol=1e-7
        ):

            raise RuntimeError(
                f"Original partition mismatch: {name}"
            )

        if not np.array_equal(

            y.to_numpy(dtype=int),

            saved["cardio"].to_numpy(dtype=int)
        ):

            raise RuntimeError(
                f"Label mismatch: {name}"
            )

    print(
        "Original training and validation "
        "partitions verified."
    )

    return X_train, X_val, y_train, y_val


# ========================================
# 3. STRATIFIED SAMPLING
# ========================================

def sample_positions(labels, size):

    positions = np.arange(len(labels))

    if size >= len(labels):

        return positions

    selected, _ = train_test_split(

        positions,

        train_size=size,

        stratify=np.asarray(labels),

        random_state=SEED
    )

    return np.sort(selected)


# ========================================
# 4. GLOBAL FEATURE IMPORTANCE
# ========================================

def save_global_importance(values):

    importance = np.mean(

        np.abs(values),

        axis=0
    )

    mean_signed = np.mean(

        values,

        axis=0
    )

    total_importance = importance.sum()

    percentages = (

        importance / total_importance * 100

        if total_importance > 0

        else np.zeros_like(importance)
    )

    global_df = pd.DataFrame({

        "feature": RAW_FEATURES,

        "display_name": [
            FEATURE_LABELS[f]
            for f in RAW_FEATURES
        ],

        "mean_abs_shap": importance,

        "mean_signed_shap": mean_signed,

        "importance_percentage": percentages

    }).sort_values(

        "mean_abs_shap",

        ascending=False

    ).reset_index(drop=True)

    global_df.insert(

        0,

        "rank",

        np.arange(1, len(global_df) + 1)
    )

    global_df.to_csv(

        RESULT_DIR / "global_feature_importance.csv",

        index=False
    )

    plot_df = global_df.sort_values(
        "mean_abs_shap"
    )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    ax.barh(

        plot_df["display_name"],

        plot_df["mean_abs_shap"]
    )

    ax.set_xlabel(
        "Mean absolute SHAP value"
    )

    ax.set_title(
        "Cardiovascular Global Feature Importance"
    )

    ax.grid(
        axis="x",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(

        FIGURE_DIR / "global_feature_importance.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)

    return global_df


# ========================================
# 5. SAVE LOCAL EXPLANATIONS
# ========================================

def save_local_explanations(
    service,
    explanation,
    X_explain,
    actual,
    probabilities,
    positions
):

    local_results = []

    for i in range(len(X_explain)):

        values = explanation.values[i]

        base = float(
            explanation.base_values[i]
        )

        prediction = float(
            probabilities[i]
        )

        features = []

        for j, feature in enumerate(RAW_FEATURES):

            raw_value = X_explain.iloc[i][feature]

            value = float(values[j])

            features.append({

                "feature": feature,

                "display_name": FEATURE_LABELS[
                    feature
                ],

                "feature_value": (

                    None if pd.isna(raw_value)

                    else float(raw_value)
                ),

                "shap_value": value,

                "contribution_percentage_points": (
                    value * 100
                ),

                "direction": (

                    "increases_probability"

                    if value > 0

                    else "decreases_probability"

                    if value < 0

                    else "neutral"
                )
            })

        features.sort(

            key=lambda item: abs(
                item["shap_value"]
            ),

            reverse=True
        )

        reconstructed = base + float(
            values.sum()
        )

        local_results.append({

            "sample_index": int(positions[i]),

            "model": service.model_name,

            "actual_class": int(actual[i]),

            "predicted_class": int(

                prediction >= service.threshold
            ),

            "positive_probability": prediction,

            "classification_threshold": (
                service.threshold
            ),

            "base_value": base,

            "total_shap_contribution": float(
                values.sum()
            ),

            "reconstructed_probability": (
                reconstructed
            ),

            "additivity_error": abs(

                prediction - reconstructed
            ),

            "top_positive_features": [

                item for item in features

                if item["shap_value"] > 0

            ][:3],

            "top_negative_features": [

                item for item in features

                if item["shap_value"] < 0

            ][:3],

            "feature_contributions": features,

            "research_only": True
        })

        # Save three individual waterfall plots.
        if i < LOCAL_EXAMPLES:

            plt.close("all")

            shap.plots.waterfall(

                explanation[i],

                max_display=len(RAW_FEATURES),

                show=False
            )

            plt.savefig(

                FIGURE_DIR / f"waterfall_{i}.png",

                dpi=300,

                bbox_inches="tight"
            )

            plt.close("all")

    return local_results


# ========================================
# 6. MAIN EXPLAINABILITY PIPELINE
# ========================================

def main():

    torch.set_num_threads(2)

    np.random.seed(SEED)

    service = FrozenCardiovascularModel()

    (
        X_train,
        X_val,
        y_train,
        y_val
    ) = load_original_partitions(service)

    background_positions = sample_positions(

        y_train,

        BACKGROUND_SIZE
    )

    explanation_positions = sample_positions(

        y_val,

        EXPLANATION_SIZE
    )

    background = X_train.iloc[

        background_positions

    ].reset_index(drop=True)

    X_explain = X_val.iloc[

        explanation_positions

    ].reset_index(drop=True)

    actual = y_val.iloc[

        explanation_positions

    ].to_numpy(dtype=int)

    background.to_csv(

        RESULT_DIR / "shap_background.csv",

        index=False
    )

    print("\nBackground samples:", len(background))

    print("Explanation samples:", len(X_explain))

    print("Original features:", len(RAW_FEATURES))

    print("Maximum evaluations:", MAX_EVALS)

    # ====================================
    # 7. INITIALISE SHAP EXPLAINER
    # ====================================

    masker = shap.maskers.Independent(

        background,

        max_samples=len(background)
    )

    explainer = shap.PermutationExplainer(

        service.predict_proba,

        masker,

        feature_names=RAW_FEATURES,

        seed=SEED
    )

    probabilities = service.predict_proba(
        X_explain
    )

    print("\nGenerating SHAP explanations...")

    start = time.perf_counter()

    raw_explanation = explainer(

        X_explain,

        max_evals=MAX_EVALS,

        batch_size=128,

        silent=False
    )

    explanation_time = (
        time.perf_counter() - start
    )

    values = np.asarray(

        raw_explanation.values,

        dtype=float
    )

    base_values = np.asarray(

        raw_explanation.base_values,

        dtype=float

    ).reshape(-1)

    expected_shape = (

        len(X_explain),

        len(RAW_FEATURES)
    )

    if values.shape != expected_shape:

        raise ValueError(
            f"Unexpected SHAP shape: {values.shape}"
        )

    if base_values.shape != (len(X_explain),):

        raise ValueError(
            "Unexpected base-value shape"
        )

    if not (
        np.isfinite(values).all()
        and np.isfinite(base_values).all()
        and np.isfinite(probabilities).all()
    ):

        raise ValueError(
            "Invalid SHAP or probability values"
        )

    # ====================================
    # 8. ADDITIVITY VERIFICATION
    # ====================================

    reconstructed = (

        base_values

        + values.sum(axis=1)
    )

    errors = np.abs(

        probabilities

        - reconstructed
    )

    max_error = float(
        errors.max()
    )

    if max_error > ADDITIVITY_TOLERANCE:

        raise RuntimeError(
            f"SHAP additivity failed: {max_error}"
        )

    print(
        "Maximum additivity error:",
        max_error
    )

    print("SHAP additivity check passed.")

    # Human-readable plot labels.
    explanation = shap.Explanation(

        values=values,

        base_values=base_values,

        data=X_explain.to_numpy(),

        feature_names=[
            FEATURE_LABELS[f]
            for f in RAW_FEATURES
        ]
    )

    # ====================================
    # 9. GLOBAL IMPORTANCE AND BEESWARM
    # ====================================

    global_importance = save_global_importance(

        values
    )

    plt.close("all")

    shap.plots.beeswarm(

        explanation,

        max_display=len(RAW_FEATURES),

        show=False
    )

    plt.savefig(

        FIGURE_DIR / "shap_beeswarm.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.close("all")

    # ====================================
    # 10. SAVE ALL SHAP VALUES
    # ====================================

    shap_df = pd.DataFrame(

        values,

        columns=RAW_FEATURES
    )

    shap_df.insert(

        0,

        "sample_index",

        explanation_positions
    )

    shap_df["base_value"] = base_values

    shap_df["positive_probability"] = probabilities

    shap_df["additivity_error"] = errors

    shap_df.to_csv(

        RESULT_DIR / "shap_values.csv",

        index=False
    )

    # ====================================
    # 11. LOCAL EXPLANATIONS AND JSON
    # ====================================

    local_results = save_local_explanations(

        service,

        explanation,

        X_explain,

        actual,

        probabilities,

        explanation_positions
    )

    output = {

        "disease": "cardiovascular",

        "model": service.model_name,

        "model_seed": service.manifest["seed"],

        "checkpoint_sha256": service.manifest[
            "checkpoint_sha256"
        ],

        "explanation_method": "SHAP Permutation",

        "output_space": "positive_probability",

        "feature_space": "original_features",

        "background_samples": len(background),

        "explained_samples": len(X_explain),

        "global_importance": (

            global_importance.to_dict(
                orient="records"
            )
        ),

        "local_explanations": local_results,

        "research_only": True,

        "disclaimer": (

            "SHAP explains model behaviour, "
            "not medical causation or validated "
            "future cardiovascular event risk."
        )
    }

    with open(

        RESULT_DIR / "shap_explanations.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            output,

            file,

            indent=4,

            allow_nan=False
        )

    # ====================================
    # 12. SAVE EXPERIMENT METADATA
    # ====================================

    metadata = {

        "model": service.model_name,

        "checkpoint_sha256": service.manifest[
            "checkpoint_sha256"
        ],

        "preprocessor_sha256": service.manifest[
            "preprocessor_sha256"
        ],

        "train_sha256": service.manifest[
            "train_sha256"
        ],

        "validation_sha256": service.manifest[
            "validation_sha256"
        ],

        "explainer": "PermutationExplainer",

        "masker": "Independent",

        "background_partition": "train",

        "explanation_partition": "validation",

        "background_samples": len(background),

        "explained_samples": len(X_explain),

        "background_positions": (
            background_positions.tolist()
        ),

        "explanation_positions": (
            explanation_positions.tolist()
        ),

        "max_evals": MAX_EVALS,

        "feature_columns": RAW_FEATURES,

        "seed": SEED,

        "shap_version": str(shap.__version__),

        "torch_version": str(torch.__version__),

        "max_additivity_error": max_error,

        "explanation_time_seconds": explanation_time,

        "test_partition_used_for_explanations": False,

        "research_only": True
    }

    with open(

        RESULT_DIR / "explanation_metadata.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            metadata,

            file,

            indent=4,

            allow_nan=False
        )

    # ====================================
    # 13. FINAL SUMMARY
    # ====================================

    print("\n" + "=" * 50)

    print("CARDIOVASCULAR SHAP RESULTS")

    print("=" * 50)

    print(

        global_importance[[

            "rank",

            "display_name",

            "mean_abs_shap",

            "importance_percentage"

        ]].to_string(index=False)
    )

    print(
        "\nMaximum additivity error:",
        max_error
    )

    print(

        "Explanation time:",
        round(explanation_time, 2),
        "seconds"
    )

    print("\nResults:", RESULT_DIR)

    print(
        "SHAP explainability completed successfully."
    )


if __name__ == "__main__":

    main()
