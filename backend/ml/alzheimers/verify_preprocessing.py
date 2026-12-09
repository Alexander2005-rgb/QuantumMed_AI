
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

METADATA_PATH = (
    ROOT / "datasets" / "metadata"
    / "alzheimers_preprocessing.json"
)


def verify_hash(info):

    path = ROOT / info["path"]

    assert path.is_file(), path

    actual_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    assert actual_hash == info["sha256"], path

    return path


with METADATA_PATH.open(
    encoding="utf-8"
) as file:

    metadata = json.load(file)


expected_dimensions = {

    "full_assessment": 38,

    "reduced_screening": 28
}


for config_name, config in metadata[
    "configurations"
].items():

    print("\nVerifying:", config_name)

    expected = expected_dimensions[
        config_name
    ]

    assert config[
        "classical_feature_count"
    ] == expected

    assert config[
        "quantum_feature_count"
    ] == 4

    assert config[
        "preprocessing_fitted_on"
    ] == "train"

    # Verify fitted artefact hashes.
    for info in config["artefacts"].values():

        verify_hash(info)

    for name, dataset in config[
        "datasets"
    ].items():

        classical_path = verify_hash(
            dataset["classical"]
        )

        quantum_path = verify_hash(
            dataset["quantum"]
        )

        if "original" in dataset:

            verify_hash(dataset["original"])

        # Verify reserved test files by hash only.
        # Detailed verification uses train/validation.
        if name == "test":

            print(
                "Test files: integrity verified"
            )

            continue

        classical = pd.read_csv(
            classical_path
        )

        quantum = pd.read_csv(
            quantum_path
        )

        assert len(classical) == (
            metadata["samples"][name]
        )

        assert len(quantum) == len(classical)

        assert classical.columns.tolist() == (

            config["classical_feature_order"]

            + ["Diagnosis"]
        )

        assert quantum.columns.tolist() == (

            config["quantum_feature_order"]

            + ["Diagnosis"]
        )

        X_classical = classical.drop(
            columns=["Diagnosis"]
        ).to_numpy()

        X_quantum = quantum.drop(
            columns=["Diagnosis"]
        ).to_numpy()

        assert X_classical.shape[1] == expected

        assert X_quantum.shape[1] == 4

        assert np.isfinite(X_classical).all()

        assert np.isfinite(X_quantum).all()

        assert np.all(X_quantum >= -1e-10)

        assert np.all(
            X_quantum <= np.pi + 1e-10
        )

        assert np.array_equal(

            classical["Diagnosis"].to_numpy(),

            quantum["Diagnosis"].to_numpy()
        )

        assert set(
            classical["Diagnosis"].unique()
        ) == {0, 1}

        print(
            f"{name}: verification passed"
        )


# Verify both configurations use the same labels.
configs = metadata["configurations"]

for name in ["train", "validation"]:

    labels = []

    for configuration in [

        "full_assessment",

        "reduced_screening"
    ]:

        path = ROOT / configs[configuration][
            "datasets"
        ][name]["classical"]["path"]

        labels.append(

            pd.read_csv(path)[
                "Diagnosis"
            ].to_numpy()
        )

    assert np.array_equal(
        labels[0],
        labels[1]
    )


assert metadata[
    "test_used_for_fitting"
] is False

assert metadata[
    "test_used_for_model_selection"
] is False

assert metadata[
    "test_used_for_evaluation"
] is False


print("\nALL PREPROCESSING CHECKS PASSED")

print("Full assessment: PASSED")

print("Reduced screening: PASSED")

print("Quantum angle encoding: PASSED")

print("Artefact integrity: PASSED")

print("Dataset alignment: PASSED")

print("Test reservation metadata: PASSED")
