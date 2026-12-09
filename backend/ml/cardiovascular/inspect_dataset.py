
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    ROOT / "datasets" / "raw"
    / "cardiovascular" / "cardio_train.csv"
)

METADATA_DIR = ROOT / "datasets" / "metadata"
METADATA_DIR.mkdir(parents=True, exist_ok=True)


def inspect_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    # Kaggle dataset commonly uses semicolons
    df = pd.read_csv(DATA_PATH, sep=";")

    # Fallback for comma-separated exports
    if len(df.columns) == 1:
        df = pd.read_csv(DATA_PATH)

    print("\n========== DATASET SHAPE ==========")
    print(df.shape)

    print("\n========== FIRST FIVE ROWS ==========")
    print(df.head())

    print("\n========== COLUMN TYPES ==========")
    print(df.dtypes)

    print("\n========== MISSING VALUES ==========")
    print(df.isnull().sum())

    print("\n========== DUPLICATE ROWS ==========")
    print(df.duplicated().sum())

    if "id" in df.columns:
        print(
            "\nDuplicate IDs:",
            df["id"].duplicated().sum()
        )

    print("\n========== TARGET DISTRIBUTION ==========")

    if "cardio" not in df.columns:
        raise ValueError(
            "Target column 'cardio' is missing"
        )

    print(df["cardio"].value_counts())
    print(
        df["cardio"].value_counts(
            normalize=True
        ) * 100
    )

    print("\n========== NUMERICAL SUMMARY ==========")
    print(df.describe().T)

    print("\n========== BASIC VALIDATION ==========")

    expected_columns = {
        "age", "gender", "height", "weight",
        "ap_hi", "ap_lo", "cholesterol",
        "gluc", "smoke", "alco",
        "active", "cardio"
    }

    missing_columns = (
        expected_columns - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    invalid_target = (
        ~df["cardio"].isin([0, 1])
    ).sum()

    print("Invalid target values:", invalid_target)

    print(
        "Non-positive systolic BP:",
        (df["ap_hi"] <= 0).sum()
    )

    print(
        "Non-positive diastolic BP:",
        (df["ap_lo"] <= 0).sum()
    )

    print(
        "Systolic BP <= Diastolic BP:",
        (df["ap_hi"] <= df["ap_lo"]).sum()
    )

    print(
        "Non-positive height:",
        (df["height"] <= 0).sum()
    )

    print(
        "Non-positive weight:",
        (df["weight"] <= 0).sum()
    )

    metadata = {
        "dataset_name": (
            "Cardiovascular Disease Dataset"
        ),
        "source": (
            "https://www.kaggle.com/datasets/"
            "sulianova/cardiovascular-disease-dataset"
        ),
        "total_records": int(len(df)),
        "total_columns": int(len(df.columns)),
        "features": [
            c for c in df.columns
            if c not in ["id", "cardio"]
        ],
        "target": "cardio",
        "target_definition": (
            "Recorded cardiovascular disease "
            "status in the source dataset"
        ),
        "target_distribution": {
            str(k): int(v)
            for k, v in
            df["cardio"].value_counts().items()
        },
        "missing_values": {
            str(k): int(v)
            for k, v in
            df.isnull().sum().items()
        },
        "duplicate_rows": int(
            df.duplicated().sum()
        ),
        "invalid_target_values": int(
            invalid_target
        ),
        "research_only": True
    }

    output_path = (
        METADATA_DIR
        / "cardiovascular_metadata.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\nMetadata saved:", output_path)


if __name__ == "__main__":
    inspect_dataset()
