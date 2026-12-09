
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_ROOT / "datasets" / "raw" / "wdbc.csv"

CLASSICAL_DIR = PROJECT_ROOT / "datasets" / "processed" / "classical"
QUANTUM_DIR = PROJECT_ROOT / "datasets" / "processed" / "quantum"

ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "preprocessors"
METADATA_DIR = PROJECT_ROOT / "datasets" / "metadata"

for directory in [
    CLASSICAL_DIR,
    QUANTUM_DIR,
    ARTIFACT_DIR,
    METADATA_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_dataset():

    print("\nLoading WDBC dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    if "diagnosis" not in df.columns:
        raise ValueError("Diagnosis column is missing.")

    print("Original dataset shape:", df.shape)

    return df


# ==========================================
# 3. DATA VALIDATION
# ==========================================

def validate_dataset(df):

    print("\nChecking dataset quality...")

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df["diagnosis"].isna().any():
        raise ValueError("Target contains missing values.")

    allowed_labels = {"B", "M"}

    actual_labels = set(
        df["diagnosis"].astype(str).str.strip().str.upper()
    )

    if not actual_labels.issubset(allowed_labels):
        raise ValueError("Unexpected diagnosis labels.")

    print("Missing values before imputation:")
    print(df.isnull().sum().sum())

    print("\nDuplicate rows:", df.duplicated().sum())


# ==========================================
# 4. SEPARATE FEATURES AND TARGET
# ==========================================

def separate_features(df):

    X = df.drop(columns=["diagnosis"]).copy()

    # Ensure all input features are numeric
    X = X.apply(pd.to_numeric, errors="raise")

    # Encode diagnosis:
    # Benign = 0
    # Malignant = 1

    y = (
        df["diagnosis"]
        .astype(str)
        .str.strip()
        .str.upper()
        .map({"B": 0, "M": 1})
        .astype(int)
    )

    print("\nFeature count:", X.shape[1])
    print("Sample count:", X.shape[0])

    print("\nTarget mapping:")
    print("Benign = 0")
    print("Malignant = 1")

    return X, y


# ==========================================
# 5. TRAIN / VALIDATION / TEST SPLIT
# ==========================================

def split_dataset(X, y):

    print("\nSplitting dataset...")

    # 70% training, 30% temporary data

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    # Divide remaining data into validation and test.
    # This produces approximately 15% validation
    # and 15% test data.

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp
    )

    print("\nSplit results:")

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    )


# ==========================================
# 6. IMPUTATION AND STANDARDISATION
# ==========================================

def preprocess_classical(
    X_train,
    X_val,
    X_test
):

    print("\nApplying imputation and scaling...")

    # Fit imputer only on training data

    imputer = SimpleImputer(strategy="median")

    X_train_imputed = imputer.fit_transform(X_train)

    X_val_imputed = imputer.transform(X_val)

    X_test_imputed = imputer.transform(X_test)

    # Fit scaler only on training data

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train_imputed
    )

    X_val_scaled = scaler.transform(
        X_val_imputed
    )

    X_test_scaled = scaler.transform(
        X_test_imputed
    )

    print("Standardisation completed.")

    return (
        X_train_scaled,
        X_val_scaled,
        X_test_scaled,
        imputer,
        scaler
    )


# ==========================================
# 7. PCA FOR QUANTUM MACHINE LEARNING
# ==========================================

def reduce_quantum_features(
    X_train_scaled,
    X_val_scaled,
    X_test_scaled
):

    print("\nApplying PCA...")

    # Initial quantum experiment:
    # 30 features -> 4 principal components

    pca = PCA(n_components=4)

    X_train_pca = pca.fit_transform(
        X_train_scaled
    )

    X_val_pca = pca.transform(
        X_val_scaled
    )

    X_test_pca = pca.transform(
        X_test_scaled
    )

    explained_variance = (
        pca.explained_variance_ratio_
    )

    print("\nPCA explained variance:")

    for i, value in enumerate(explained_variance):
        print(f"PC{i + 1}: {value:.4f}")

    print(
        "\nTotal explained variance:",
        round(explained_variance.sum() * 100, 2),
        "%"
    )

    return (
        X_train_pca,
        X_val_pca,
        X_test_pca,
        pca
    )


# ==========================================
# 8. SAVE PROCESSED DATASETS
# ==========================================

def save_dataset(X, y, directory, prefix, names):

    df = pd.DataFrame(
        X,
        columns=names
    )

    df["diagnosis"] = np.asarray(y)

    output_file = directory / f"{prefix}.csv"

    df.to_csv(output_file, index=False)

    print("Saved:", output_file)


# ==========================================
# 9. MAIN PIPELINE
# ==========================================

def main():

    df = load_dataset()

    validate_dataset(df)

    X, y = separate_features(df)

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = split_dataset(X, y)

    # Classical preprocessing

    (
        X_train_scaled,
        X_val_scaled,
        X_test_scaled,
        imputer,
        scaler
    ) = preprocess_classical(
        X_train,
        X_val,
        X_test
    )

    # Quantum preprocessing

    (
        X_train_pca,
        X_val_pca,
        X_test_pca,
        pca
    ) = reduce_quantum_features(
        X_train_scaled,
        X_val_scaled,
        X_test_scaled
    )

    # Original feature names

    classical_features = X.columns.tolist()

    quantum_features = [
        "PC1", "PC2", "PC3", "PC4"
    ]

    # Save classical datasets

    save_dataset(
        X_train_scaled, y_train,
        CLASSICAL_DIR,
        "wdbc_train",
        classical_features
    )

    save_dataset(
        X_val_scaled, y_val,
        CLASSICAL_DIR,
        "wdbc_validation",
        classical_features
    )

    save_dataset(
        X_test_scaled, y_test,
        CLASSICAL_DIR,
        "wdbc_test",
        classical_features
    )

    # Save quantum datasets

    save_dataset(
        X_train_pca, y_train,
        QUANTUM_DIR,
        "wdbc_train_pca",
        quantum_features
    )

    save_dataset(
        X_val_pca, y_val,
        QUANTUM_DIR,
        "wdbc_validation_pca",
        quantum_features
    )

    save_dataset(
        X_test_pca, y_test,
        QUANTUM_DIR,
        "wdbc_test_pca",
        quantum_features
    )

    # Save fitted preprocessing objects

    preprocessing_objects = {
        "imputer": imputer,
        "scaler": scaler,
        "pca": pca,
        "classical_features": classical_features,
        "quantum_features": quantum_features,
        "target_mapping": {
            "B": 0,
            "M": 1
        }
    }

    joblib.dump(
        preprocessing_objects,
        ARTIFACT_DIR / "wdbc_preprocessor.joblib"
    )

    # Save experiment metadata

    metadata = {
        "dataset": "Wisconsin Diagnostic Breast Cancer",
        "source": "UCI Machine Learning Repository",
        "total_samples": int(len(df)),
        "original_features": int(X.shape[1]),
        "quantum_features": 4,
        "target_mapping": {
            "Benign": 0,
            "Malignant": 1
        },
        "split_sizes": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test))
        },
        "pca_explained_variance": (
            pca.explained_variance_ratio_.tolist()
        ),
        "random_state": 42
    }

    with open(
        METADATA_DIR / "wdbc_metadata.json",
        "w"
    ) as file:

        json.dump(metadata, file, indent=4)

    print("\n================================")
    print("PREPROCESSING COMPLETED")
    print("================================")

    print("Classical features:", X_train_scaled.shape[1])
    print("Quantum features:", X_train_pca.shape[1])

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Testing samples:", len(X_test))

    print("\nAll datasets and artifacts saved successfully!")


if __name__ == "__main__":
    main()
