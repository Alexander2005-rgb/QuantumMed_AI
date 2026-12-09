
import json
import time
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    matthews_corrcoef
)

from qiskit.circuit.library import zz_feature_map

from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC


# ==========================================
# PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = (
    ROOT / "datasets" / "processed" /
    "quantum" / "experiment_001"
)

MODEL_DIR = ROOT / "artifacts" / "quantum_models"

RESULT_DIR = ROOT / "research" / "results" / "quantum"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# CONFIGURATION
# ==========================================

NUM_QUBITS = 4
FEATURE_DIMENSION = 4
FEATURE_MAP_REPS = 1
RANDOM_STATE = 42


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    train = pd.read_csv(
        DATA_DIR / "quantum_train.csv"
    )

    validation = pd.read_csv(
        DATA_DIR / "quantum_validation.csv"
    )

    X_train = train.drop(columns=["diagnosis"]).to_numpy(
        dtype=float
    )

    y_train = train["diagnosis"].to_numpy(dtype=int)

    X_val = validation.drop(columns=["diagnosis"]).to_numpy(
        dtype=float
    )

    y_val = validation["diagnosis"].to_numpy(dtype=int)

    if X_train.shape[1] != FEATURE_DIMENSION:
        raise ValueError("Expected exactly four input features.")

    if X_train.shape[1] != NUM_QUBITS:
        raise ValueError("Feature dimension and qubit count must match.")

    return X_train, y_train, X_val, y_val


# ==========================================
# BUILD QUANTUM FEATURE MAP
# ==========================================

def create_feature_map():

    feature_map = zz_feature_map(
        feature_dimension=NUM_QUBITS,
        reps=FEATURE_MAP_REPS,
        entanglement="linear"
    )

    print("\nQuantum feature map created.")

    print("Qubits:", feature_map.num_qubits)
    print("Parameters:", feature_map.num_parameters)
    print("Circuit depth:", feature_map.depth())

    return feature_map


# ==========================================
# BUILD QSVM
# ==========================================

def create_qsvm(feature_map):

    quantum_kernel = FidelityQuantumKernel(
        feature_map=feature_map,
        enforce_psd=True
    )

    model = QSVC(
        quantum_kernel=quantum_kernel,
        C=1.0
    )

    return model


# ==========================================
# EVALUATION
# ==========================================

def evaluate_model(model, X_val, y_val):

    predictions = np.asarray(
        model.predict(X_val)
    ).astype(int).ravel()

    # Decision scores are used for ROC-AUC.
    scores = np.asarray(
        model.decision_function(X_val)
    ).ravel()

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0.0
    )

    metrics = {

        "accuracy": float(
            accuracy_score(y_val, predictions)
        ),

        "precision": float(
            precision_score(
                y_val,
                predictions,
                zero_division=0
            )
        ),

        "sensitivity": float(
            recall_score(
                y_val,
                predictions,
                zero_division=0
            )
        ),

        "specificity": float(specificity),

        "f1_score": float(
            f1_score(
                y_val,
                predictions,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_val, scores)
        ),

        "mcc": float(
            matthews_corrcoef(y_val, predictions)
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

    return metrics, predictions


# ==========================================
# MAIN TRAINING
# ==========================================

def main():

    print("\n================================")
    print("QUANTUM SVM TRAINING")
    print("================================")

    X_train, y_train, X_val, y_val = load_data()

    print("\nTraining shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    feature_map = create_feature_map()

    model = create_qsvm(feature_map)

    print("\nStarting quantum kernel training...")

    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    print("\nTraining completed!")

    print("Training time:", round(training_time, 2), "seconds")

    print("\nEvaluating QSVM...")

    metrics, predictions = evaluate_model(
        model,
        X_val,
        y_val
    )

    print("\nQSVM validation results:")

    for name, value in metrics.items():

        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    # Save Qiskit model using its supported save method.
    model_path = MODEL_DIR / "qsvm_experiment_001.model"

    model.save(str(model_path))

    # Save metrics
    results = {
        "model": "QSVM",
        "framework": "Qiskit",
        "qubits": NUM_QUBITS,
        "feature_dimension": FEATURE_DIMENSION,
        "feature_map": "ZZFeatureMap",
        "feature_map_reps": FEATURE_MAP_REPS,
        "training_samples": len(X_train),
        "validation_samples": len(X_val),
        "training_time_seconds": training_time,
        "metrics": metrics
    }

    with open(
        RESULT_DIR / "qsvm_validation_results.json",
        "w"
    ) as file:

        json.dump(results, file, indent=4)

    prediction_df = pd.DataFrame({
        "actual": y_val,
        "predicted": predictions
    })

    prediction_df.to_csv(
        RESULT_DIR / "qsvm_validation_predictions.csv",
        index=False
    )

    print("\nModel saved:", model_path)

    print("\nQSVM experiment completed!")


if __name__ == "__main__":
    main()
