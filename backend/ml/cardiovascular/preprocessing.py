
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    MinMaxScaler
)


# ========================================
# CONFIGURATION
# ========================================

ROOT = Path(__file__).resolve().parents[3]

RAW_PATH = (
    ROOT / "datasets" / "raw"
    / "cardiovascular" / "cardio_train.csv"
)

CLASSICAL_DIR = (
    ROOT / "datasets" / "processed"
    / "cardiovascular" / "classical"
)

QUANTUM_DIR = (
    ROOT / "datasets" / "processed"
    / "cardiovascular" / "quantum"
)

ARTIFACT_DIR = (
    ROOT / "artifacts" / "cardiovascular"
    / "preprocessors"
)

RESULT_DIR = (
    ROOT / "research" / "results"
    / "cardiovascular" / "preprocessing"
)

METADATA_DIR = ROOT / "datasets" / "metadata"

for directory in [
    CLASSICAL_DIR,
    QUANTUM_DIR,
    ARTIFACT_DIR,
    RESULT_DIR,
    METADATA_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


SEED = 42
TARGET = "cardio"
NUM_QUBITS = 4

NUMERIC_FEATURES = [
    "age_years",
    "height",
    "weight",
    "ap_hi",
    "ap_lo"
]

CATEGORICAL_FEATURES = [
    "gender",
    "cholesterol",
    "gluc"
]

BINARY_FEATURES = [
    "smoke",
    "alco",
    "active"
]

RAW_FEATURES = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
    + BINARY_FEATURES
)


# ========================================
# 1. LOAD DATASET
# ========================================

def load_dataset():

    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Dataset missing: {RAW_PATH}"
        )

    df = pd.read_csv(
        RAW_PATH,
        sep=";"
    )

    if len(df.columns) == 1:
        df = pd.read_csv(RAW_PATH)

    print("Original dataset:", df.shape)

    required = {
        "age", "gender", "height",
        "weight", "ap_hi", "ap_lo",
        "cholesterol", "gluc",
        "smoke", "alco", "active",
        TARGET
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    return df


# ========================================
# 2. CLEAN DATASET
# ========================================

def clean_dataset(df):

    df = df.copy()

    report = {
        "original_rows": int(len(df))
    }

    # Convert required columns to numeric.
    # Invalid text values become missing.
    columns = [
        "age", "gender", "height",
        "weight", "ap_hi", "ap_lo",
        "cholesterol", "gluc",
        "smoke", "alco", "active",
        TARGET
    ]

    for column in columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # The target must be known and binary.
    df = df[df[TARGET].isin([0, 1])].copy()

    report["after_target_validation"] = int(
        len(df)
    )

    # Convert age in days to years.
    df["age_years"] = (
        df["age"] / 365.25
    )

    df = df.drop(columns=["age"])

    # Remove record identifier from predictors.
    df = df.drop(
        columns=["id"],
        errors="ignore"
    )

    # Conservative plausibility checks.
    # Missing numerical values are retained
    # for training-fitted imputation.
    bounds = {
        "age_years": (18, 100),
        "height": (100, 230),
        "weight": (25, 300),
        "ap_hi": (70, 250),
        "ap_lo": (40, 150)
    }

    valid = pd.Series(
        True,
        index=df.index
    )

    for column, (lower, upper) in bounds.items():

        valid &= (
            df[column].isna()
            | df[column].between(
                lower, upper
            )
        )

    # Reject inconsistent measured BP pairs.
    bp_complete = (
        df["ap_hi"].notna()
        & df["ap_lo"].notna()
    )

    valid &= (
        ~bp_complete
        | (df["ap_hi"] > df["ap_lo"])
    )

    # Reject unexpected categorical codes.
    valid_categories = {
        "gender": [1, 2],
        "cholesterol": [1, 2, 3],
        "gluc": [1, 2, 3],
        "smoke": [0, 1],
        "alco": [0, 1],
        "active": [0, 1]
    }

    for column, allowed in valid_categories.items():

        valid &= (
            df[column].isna()
            | df[column].isin(allowed)
        )

    df = df.loc[valid].copy()

    report["after_plausibility_checks"] = int(
        len(df)
    )

    # Remove exact duplicates excluding id.
    # A repeated predictor vector with a
    # conflicting label is also ambiguous.
    conflicting = (
        df.groupby(
            RAW_FEATURES,
            dropna=False
        )[TARGET]
        .transform("nunique") > 1
    )

    report["conflicting_label_rows"] = int(
        conflicting.sum()
    )

    df = df.loc[~conflicting].copy()

    before_duplicates = len(df)

    df = df.drop_duplicates(
        subset=RAW_FEATURES + [TARGET]
    )

    report["exact_duplicates_removed"] = int(
        before_duplicates - len(df)
    )

    df = df.reset_index(drop=True)

    if df[TARGET].nunique() != 2:
        raise ValueError(
            "Both target classes are required"
        )

    report["clean_rows"] = int(len(df))

    report["removed_rows"] = int(
        report["original_rows"] - len(df)
    )

    report["missing_values_after_cleaning"] = {
        k: int(v)
        for k, v in df.isna().sum().items()
    }

    return df, report


# ========================================
# 3. STRATIFIED DATA SPLIT
# ========================================

def split_dataset(df):

    X = df[RAW_FEATURES]
    y = df[TARGET].astype(int)

    # First split: 70% train, 30% temporary
    X_train, X_temp, y_train, y_temp = (
        train_test_split(
            X,
            y,
            test_size=0.30,
            random_state=SEED,
            stratify=y
        )
    )

    # Split temporary 30% equally:
    # 15% validation, 15% test
    X_val, X_test, y_val, y_test = (
        train_test_split(
            X_temp,
            y_temp,
            test_size=0.50,
            random_state=SEED,
            stratify=y_temp
        )
    )

    print("\nDataset split:")
    print("Train:", len(X_train))
    print("Validation:", len(X_val))
    print("Test:", len(X_test))

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    )


# ========================================
# 4. CLASSICAL PREPROCESSOR
# ========================================

def build_preprocessor():

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                categories=[
                    [1, 2],
                    [1, 2, 3],
                    [1, 2, 3]
                ],
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    binary_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        )
    ])

    return ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        ),
        (
            "binary",
            binary_pipeline,
            BINARY_FEATURES
        )
    ])


# ========================================
# 5. SAVE CLASSICAL DATASETS
# ========================================

def save_classical(
    X_train, X_val, X_test,
    y_train, y_val, y_test
):

    preprocessor = build_preprocessor()

    # Fit only on training records.
    train_processed = preprocessor.fit_transform(
        X_train
    )

    val_processed = preprocessor.transform(
        X_val
    )

    test_processed = preprocessor.transform(
        X_test
    )

    feature_names = (
        preprocessor.get_feature_names_out()
        .tolist()
    )

    splits = {
        "train": (train_processed, y_train),
        "validation": (val_processed, y_val),
        "test": (test_processed, y_test)
    }

    for name, (features, labels) in splits.items():

        output = pd.DataFrame(
            features,
            columns=feature_names
        )

        output[TARGET] = (
            labels.to_numpy(dtype=int)
        )

        output.to_csv(
            CLASSICAL_DIR
            / f"cardio_{name}.csv",
            index=False
        )

    joblib.dump(
        preprocessor,
        ARTIFACT_DIR
        / "cardio_preprocessor.joblib"
    )

    return (
        train_processed,
        val_processed,
        test_processed,
        feature_names
    )


# ========================================
# 6. QUANTUM PREPROCESSING
# ========================================

def save_quantum(
    train_processed,
    val_processed,
    test_processed,
    y_train,
    y_val,
    y_test
):

    # PCA is fitted only on training data.
    pca = PCA(
        n_components=NUM_QUBITS,
        random_state=SEED
    )

    train_pca = pca.fit_transform(
        train_processed
    )

    val_pca = pca.transform(
        val_processed
    )

    test_pca = pca.transform(
        test_processed
    )

    # Map training PCA values into [0, pi].
    # Validation/test values are clipped.
    angle_scaler = MinMaxScaler(
        feature_range=(0, np.pi),
        clip=True
    )

    train_angles = angle_scaler.fit_transform(
        train_pca
    )

    val_angles = angle_scaler.transform(
        val_pca
    )

    test_angles = angle_scaler.transform(
        test_pca
    )

    quantum_columns = [
        f"q_feature_{i}"
        for i in range(NUM_QUBITS)
    ]

    splits = {
        "train": (train_angles, y_train),
        "validation": (val_angles, y_val),
        "test": (test_angles, y_test)
    }

    for name, (features, labels) in splits.items():

        output = pd.DataFrame(
            features,
            columns=quantum_columns
        )

        output[TARGET] = (
            labels.to_numpy(dtype=int)
        )

        output.to_csv(
            QUANTUM_DIR
            / f"cardio_{name}_quantum.csv",
            index=False
        )

    joblib.dump(
        pca,
        ARTIFACT_DIR
        / "cardio_pca.joblib"
    )

    joblib.dump(
        angle_scaler,
        ARTIFACT_DIR
        / "cardio_angle_scaler.joblib"
    )

    return {
        "quantum_features": quantum_columns,
        "pca_explained_variance_ratio": (
            pca.explained_variance_ratio_.tolist()
        ),
        "total_explained_variance": float(
            pca.explained_variance_ratio_.sum()
        )
    }


# ========================================
# 7. SAVE RESEARCH METADATA
# ========================================

def save_metadata(
    cleaning_report,
    y_train,
    y_val,
    y_test,
    feature_names,
    quantum_info
):

    metadata = {
        "dataset": (
            "Cardiovascular Disease Dataset"
        ),
        "target": TARGET,
        "target_definition": (
            "Recorded cardiovascular disease "
            "status in the dataset"
        ),
        "random_seed": SEED,
        "split_ratio": {
            "train": 0.70,
            "validation": 0.15,
            "test": 0.15
        },
        "samples": {
            "train": len(y_train),
            "validation": len(y_val),
            "test": len(y_test)
        },
        "class_distribution": {
            "train": (
                y_train.value_counts()
                .sort_index()
                .to_dict()
            ),
            "validation": (
                y_val.value_counts()
                .sort_index()
                .to_dict()
            ),
            "test": (
                y_test.value_counts()
                .sort_index()
                .to_dict()
            )
        },
        "raw_feature_order": RAW_FEATURES,
        "classical_feature_order": feature_names,
        "quantum": quantum_info,
        "cleaning": cleaning_report,
        "preprocessing_fitted_on": (
            "Training partition only"
        ),
        "test_set_status": (
            "Reserved for final evaluation"
        ),
        "research_only": True
    }

    path = (
        METADATA_DIR
        / "cardiovascular_preprocessing.json"
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4
        )

    return metadata


# ========================================
# 8. MAIN PIPELINE
# ========================================

def main():

    print("\nCARDIOVASCULAR PREPROCESSING")
    print("=" * 45)

    df = load_dataset()

    clean_df, cleaning_report = (
        clean_dataset(df)
    )

    print("\nCleaning report:")
    print(cleaning_report)

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = split_dataset(clean_df)

    (
        train_processed,
        val_processed,
        test_processed,
        feature_names
    ) = save_classical(
        X_train, X_val, X_test,
        y_train, y_val, y_test
    )

    quantum_info = save_quantum(
        train_processed,
        val_processed,
        test_processed,
        y_train,
        y_val,
        y_test
    )

    save_metadata(
        cleaning_report,
        y_train,
        y_val,
        y_test,
        feature_names,
        quantum_info
    )

    print("\nPreprocessing completed!")
    print(
        "Classical features:",
        len(feature_names)
    )
    print(
        "Quantum features:",
        NUM_QUBITS
    )
    print(
        "PCA explained variance:",
        round(
            quantum_info[
                "total_explained_variance"
            ],
            4
        )
    )


if __name__ == "__main__":
    main()
