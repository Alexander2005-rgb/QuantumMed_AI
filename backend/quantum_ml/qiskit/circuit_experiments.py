
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qiskit.circuit.library import (
    zz_feature_map,
    real_amplitudes
)

from qiskit_machine_learning.algorithms import QSVC, VQC
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.optimizers import COBYLA
from qiskit_machine_learning.primitives import QMLSampler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix
)


# -----------------------------------------
# 1. PATH CONFIGURATION
# -----------------------------------------

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = (
    ROOT / "datasets" / "processed"
    / "quantum" / "experiment_001"
)

OUTPUT_DIR = (
    ROOT / "research" / "results"
    / "quantum" / "circuit_experiments"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------
# 2. EXPERIMENT CONFIGURATIONS
# -----------------------------------------

EXPERIMENTS = [
    {
        "id": "E01",
        "model": "QSVM",
        "qubits": 2,
        "feature_reps": 1,
        "ansatz_reps": None
    },
    {
        "id": "E02",
        "model": "QSVM",
        "qubits": 4,
        "feature_reps": 1,
        "ansatz_reps": None
    },
    {
        "id": "E03",
        "model": "QSVM",
        "qubits": 4,
        "feature_reps": 2,
        "ansatz_reps": None
    },
    {
        "id": "E04",
        "model": "VQC",
        "qubits": 4,
        "feature_reps": 1,
        "ansatz_reps": 1
    },
    {
        "id": "E05",
        "model": "VQC",
        "qubits": 4,
        "feature_reps": 1,
        "ansatz_reps": 2
    },
    {
        "id": "E06",
        "model": "VQC",
        "qubits": 4,
        "feature_reps": 2,
        "ansatz_reps": 2
    }
]

MAX_ITERATIONS = 30
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)


# -----------------------------------------
# 3. LOAD DATA
# -----------------------------------------

def load_dataset(filename):

    df = pd.read_csv(DATA_DIR / filename)

    target = next(
        (
            c for c in ["diagnosis", "target", "label"]
            if c in df.columns
        ),
        None
    )

    if target is None:
        raise ValueError("Target column not found")

    features = [
        c for c in df.select_dtypes(
            include=[np.number]
        ).columns
        if c != target
    ]

    if len(features) != 4:
        raise ValueError(
            "Expected four quantum PCA features"
        )

    X = df[features].to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=int)

    if not np.isfinite(X).all():
        raise ValueError("Invalid feature values")

    return X, y, features


X_train_full, y_train, train_columns = load_dataset(
    "quantum_train.csv"
)

X_val_full, y_val, val_columns = load_dataset(
    "quantum_validation.csv"
)

if train_columns != val_columns:
    raise ValueError("Feature order mismatch")

print("Training samples:", len(y_train))
print("Validation samples:", len(y_val))


# -----------------------------------------
# 4. METRIC CALCULATION
# -----------------------------------------

def evaluate(y_true, y_pred):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0 else 0.0
    )

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "sensitivity": float(
            recall_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "specificity": float(specificity),
        "f1_score": float(
            f1_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "mcc": float(
            matthews_corrcoef(y_true, y_pred)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# -----------------------------------------
# 5. RUN SINGLE EXPERIMENT
# -----------------------------------------

def run_experiment(config):

    experiment_id = config["id"]
    model_type = config["model"]
    qubits = config["qubits"]

    print(
        f"\nRunning {experiment_id}: "
        f"{model_type}, {qubits} qubits"
    )

    # The first 2 or 4 PCA components are used.
    X_train = X_train_full[:, :qubits]
    X_val = X_val_full[:, :qubits]

    feature_map = zz_feature_map(
        feature_dimension=qubits,
        reps=config["feature_reps"],
        entanglement="linear"
    )

    feature_circuit = feature_map.decompose()

    result = {
        **config,
        "feature_map_depth": int(
            feature_circuit.depth()
        ),
        "feature_map_size": int(
            feature_circuit.size()
        )
    }

    start_time = time.perf_counter()

    if model_type == "QSVM":

        kernel = FidelityQuantumKernel(
            feature_map=feature_map,
            enforce_psd=True
        )

        model = QSVC(
            quantum_kernel=kernel,
            C=1.0
        )

        model.fit(X_train, y_train)

        result["trainable_parameters"] = 0
        result["ansatz_depth"] = None

    else:

        ansatz = real_amplitudes(
            num_qubits=qubits,
            reps=config["ansatz_reps"],
            entanglement="linear"
        )

        ansatz_circuit = ansatz.decompose()

        result["trainable_parameters"] = int(
            ansatz.num_parameters
        )

        result["ansatz_depth"] = int(
            ansatz_circuit.depth()
        )

        model = VQC(
            feature_map=feature_map,
            ansatz=ansatz,
            optimizer=COBYLA(
                maxiter=MAX_ITERATIONS
            ),
            sampler=QMLSampler(shots=None),
            loss="cross_entropy"
        )

        model.fit(X_train, y_train)

    training_time = (
        time.perf_counter() - start_time
    )

    prediction_start = time.perf_counter()

    predictions = np.asarray(
        model.predict(X_val)
    )

    if predictions.ndim == 2:
        predictions = np.argmax(
            predictions,
            axis=1
        )

    predictions = predictions.reshape(-1).astype(int)

    prediction_time = (
        time.perf_counter() - prediction_start
    )

    result.update(
        evaluate(y_val, predictions)
    )

    result["training_time_seconds"] = float(
        training_time
    )

    result["prediction_time_seconds"] = float(
        prediction_time
    )

    result["max_iterations"] = (
        MAX_ITERATIONS
        if model_type == "VQC"
        else None
    )

    pd.DataFrame({
        "actual": y_val,
        "predicted": predictions
    }).to_csv(
        OUTPUT_DIR / f"{experiment_id}_predictions.csv",
        index=False
    )

    print(
        f"Accuracy: {result['accuracy']:.4f}"
    )

    print(
        f"Sensitivity: {result['sensitivity']:.4f}"
    )

    print(
        f"Training time: {training_time:.2f}s"
    )

    return result


# -----------------------------------------
# 6. EXECUTE EXPERIMENTS
# -----------------------------------------

results = []

for config in EXPERIMENTS:

    result = run_experiment(config)

    results.append(result)

    # Save incrementally to avoid losing
    # completed experiments.
    pd.DataFrame(results).to_csv(
        OUTPUT_DIR / "circuit_results.csv",
        index=False
    )


# -----------------------------------------
# 7. SAVE FINAL RESULTS
# -----------------------------------------

with open(
    OUTPUT_DIR / "circuit_results.json",
    "w"
) as file:

    json.dump(
        results,
        file,
        indent=4
    )

print("\nAll experiments completed!")

print(
    pd.DataFrame(results)[[
        "id",
        "model",
        "qubits",
        "accuracy",
        "sensitivity",
        "training_time_seconds"
    ]].to_string(index=False)
)
