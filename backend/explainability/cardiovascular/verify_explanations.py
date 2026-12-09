
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

RESULT_DIR = (
    ROOT / "research" / "results"
    / "cardiovascular" / "explainability"
)

FINAL_DIR = (
    ROOT / "artifacts"
    / "cardiovascular" / "final_model"
)


# Load generated outputs.

importance = pd.read_csv(

    RESULT_DIR / "global_feature_importance.csv"
)

shap_values = pd.read_csv(

    RESULT_DIR / "shap_values.csv"
)

with open(

    RESULT_DIR / "shap_explanations.json",

    encoding="utf-8"

) as file:

    explanations = json.load(file)

with open(

    RESULT_DIR / "explanation_metadata.json",

    encoding="utf-8"

) as file:

    metadata = json.load(file)

with open(

    FINAL_DIR / "selection_manifest.json",

    encoding="utf-8"

) as file:

    manifest = json.load(file)


# Verify model identity.

assert explanations["model"] == manifest["model"]

assert metadata["checkpoint_sha256"] == (
    manifest["checkpoint_sha256"]
)


# Verify dimensions.

assert len(importance) == 11

assert len(shap_values) == 32

assert len(
    explanations["local_explanations"]
) == 32

assert importance["feature"].is_unique


# Verify importance values.

assert np.isfinite(
    importance["mean_abs_shap"]
).all()

assert (
    importance["mean_abs_shap"] >= 0
).all()

if importance["mean_abs_shap"].sum() > 0:

    assert np.isclose(

        importance["importance_percentage"].sum(),

        100,

        atol=1e-5
    )


# Verify local explanation additivity.

for record in explanations["local_explanations"]:

    features = record["feature_contributions"]

    assert len(features) == 11

    assert len({

        feature["feature"]

        for feature in features

    }) == 11

    total = sum(

        feature["shap_value"]

        for feature in features
    )

    reconstructed = (

        record["base_value"]

        + total
    )

    probability = record[
        "positive_probability"
    ]

    assert 0 <= probability <= 1

    assert np.isclose(

        reconstructed,

        probability,

        atol=1e-4,

        rtol=0
    )

    assert record["predicted_class"] == int(

        probability >= manifest[
            "classification_threshold"
        ]
    )


assert metadata[
    "test_partition_used_for_explanations"
] is False


# Verify generated figures.

expected_figures = [

    "global_feature_importance.png",

    "shap_beeswarm.png",

    "waterfall_0.png",

    "waterfall_1.png",

    "waterfall_2.png"
]

for filename in expected_figures:

    path = RESULT_DIR / "figures" / filename

    assert path.exists(), filename

    assert path.stat().st_size > 0


print("\nSHAP VERIFICATION SUCCESSFUL")

print("Model identity: PASSED")

print("Global feature count: PASSED")

print("Explanation dimensions: PASSED")

print("Feature contribution additivity: PASSED")

print("Prediction consistency: PASSED")

print("Figure generation: PASSED")

print("Test exclusion metadata: PASSED")

print("\nMaximum additivity error:")

print(metadata["max_additivity_error"])
