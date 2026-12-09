
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


# ==========================================
# PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "datasets" / "processed" / "quantum"

OUTPUT_DIR = DATA_DIR / "experiment_001"

ARTIFACT_DIR = ROOT / "artifacts" / "preprocessors"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# CONFIGURATION
# ==========================================

RANDOM_STATE = 42

TRAIN_SIZE = 80
VALIDATION_SIZE = 40

ANGLE_MIN = 0.0
ANGLE_MAX = np.pi


# ==========================================
# LOAD PCA DATA
# ==========================================

def load_data():

    train = pd.read_csv(
        DATA_DIR / "wdbc_train_pca.csv"
    )

    validation = pd.read_csv(
        DATA_DIR / "wdbc_validation_pca.csv"
    )

    X_train = train.drop(columns=["diagnosis"])
    y_train = train["diagnosis"].astype(int)

    X_val = validation.drop(columns=["diagnosis"])
    y_val = validation["diagnosis"].astype(int)

    return X_train, y_train, X_val, y_val


# ==========================================
# STRATIFIED SUBSAMPLING
# ==========================================

def select_subset(X_train, y_train, X_val, y_val):

    if TRAIN_SIZE > len(X_train):
        raise ValueError("Training subset is too large.")

    if VALIDATION_SIZE > len(X_val):
        raise ValueError("Validation subset is too large.")

    X_train_small, _, y_train_small, _ = train_test_split(
        X_train,
        y_train,
        train_size=TRAIN_SIZE,
        stratify=y_train,
        random_state=RANDOM_STATE
    )

    X_val_small, _, y_val_small, _ = train_test_split(
        X_val,
        y_val,
        train_size=VALIDATION_SIZE,
        stratify=y_val,
        random_state=RANDOM_STATE
    )

    return (
        X_train_small,
        y_train_small,
        X_val_small,
        y_val_small
    )


# ==========================================
# SCALE PCA COMPONENTS TO QUANTUM ANGLES
# ==========================================

def scale_angles(X_train, X_val):

    scaler = MinMaxScaler(
        feature_range=(ANGLE_MIN, ANGLE_MAX),
        clip=True
    )

    X_train_angles = scaler.fit_transform(X_train)

    X_val_angles = scaler.transform(X_val)

    return X_train_angles, X_val_angles, scaler


# ==========================================
# SAVE DATA
# ==========================================

def save_data(X, y, filename):

    columns = ["PC1", "PC2", "PC3", "PC4"]

    df = pd.DataFrame(
        X,
        columns=columns
    )

    df["diagnosis"] = np.asarray(y)

    df.to_csv(
        OUTPUT_DIR / filename,
        index=False
    )


# ==========================================
# MAIN
# ==========================================

def main():

    print("Preparing quantum experiment data...")

    X_train, y_train, X_val, y_val = load_data()

    (
        X_train_small,
        y_train_small,
        X_val_small,
        y_val_small
    ) = select_subset(
        X_train,
        y_train,
        X_val,
        y_val
    )

    (
        X_train_angles,
        X_val_angles,
        angle_scaler
    ) = scale_angles(
        X_train_small,
        X_val_small
    )

    save_data(
        X_train_angles,
        y_train_small,
        "quantum_train.csv"
    )

    save_data(
        X_val_angles,
        y_val_small,
        "quantum_validation.csv"
    )

    joblib.dump(
        angle_scaler,
        ARTIFACT_DIR / "quantum_angle_scaler.joblib"
    )

    metadata = {
        "experiment": "Experiment 001",
        "dataset": "WDBC",
        "encoding": "Angle encoding",
        "qubits": 4,
        "input_features": 4,
        "training_samples": len(X_train_angles),
        "validation_samples": len(X_val_angles),
        "angle_range": [ANGLE_MIN, ANGLE_MAX],
        "random_state": RANDOM_STATE
    }

    with open(
        OUTPUT_DIR / "quantum_metadata.json",
        "w"
    ) as file:

        json.dump(metadata, file, indent=4)

    print("\nQuantum data preparation completed!")

    print("Training shape:", X_train_angles.shape)
    print("Validation shape:", X_val_angles.shape)

    print("\nTraining class distribution:")
    print(y_train_small.value_counts())

    print("\nValidation class distribution:")
    print(y_val_small.value_counts())

    print("\nAngle range:")
    print("Minimum:", X_train_angles.min())
    print("Maximum:", X_train_angles.max())


if __name__ == "__main__":
    main()
