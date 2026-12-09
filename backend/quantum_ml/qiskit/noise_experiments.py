
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector

from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    depolarizing_error,
    ReadoutError
)

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix
)


# --------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = (
    ROOT / "datasets" / "processed"
    / "quantum" / "experiment_001"
)

OUT_DIR = (
    ROOT / "research" / "results"
    / "quantum" / "noise_experiments"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
QUBITS = 4
SHOTS = 1024

TRAIN_SAMPLES = 32
VAL_SAMPLES = 20

BATCH_SIZE = 100

EXPERIMENTS = [
    {"id": "N00", "gate": 0.0, "readout": 0.0},
    {"id": "N01", "gate": 0.001, "readout": 0.0},
    {"id": "N02", "gate": 0.005, "readout": 0.0},
    {"id": "N03", "gate": 0.01, "readout": 0.0},
    {"id": "N04", "gate": 0.0, "readout": 0.01},
    {"id": "N05", "gate": 0.0, "readout": 0.03},
    {"id": "N06", "gate": 0.01, "readout": 0.01},
]


# --------------------------------------------
# 2. LOAD THE EXISTING QUANTUM DATA
# --------------------------------------------

def load_data(filename):
    df = pd.read_csv(DATA_DIR / filename)

    target = next(
        (c for c in ["diagnosis", "target", "label"]
         if c in df.columns),
        None
    )

    if target is None:
        raise ValueError("Target column not found")

    feature_cols = [
        c for c in df.select_dtypes(
            include=[np.number]
        ).columns
        if c != target
    ]

    if len(feature_cols) != QUBITS:
        raise ValueError("Expected four PCA features")

    X = df[feature_cols].to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=int)

    if not np.isfinite(X).all():
        raise ValueError("Non-finite feature values")

    return X, y


X_train_all, y_train_all = load_data(
    "quantum_train.csv"
)

X_val_all, y_val_all = load_data(
    "quantum_validation.csv"
)

X_train, _, y_train, _ = train_test_split(
    X_train_all,
    y_train_all,
    train_size=TRAIN_SAMPLES,
    random_state=SEED,
    stratify=y_train_all
)

X_val, _, y_val, _ = train_test_split(
    X_val_all,
    y_val_all,
    train_size=VAL_SAMPLES,
    random_state=SEED,
    stratify=y_val_all
)


# --------------------------------------------
# 3. FEATURE MAP
# --------------------------------------------

feature_map = zz_feature_map(
    feature_dimension=QUBITS,
    reps=1,
    entanglement="linear"
)


def encoding_circuit(x):
    return feature_map.assign_parameters(
        np.asarray(x, dtype=float)
    )


# --------------------------------------------
# 4. EXACT QUANTUM KERNEL
# --------------------------------------------

def exact_kernel(X1, X2):
    states1 = [
        Statevector.from_instruction(
            encoding_circuit(x)
        ).data
        for x in X1
    ]

    states2 = [
        Statevector.from_instruction(
            encoding_circuit(x)
        ).data
        for x in X2
    ]

    A = np.asarray(states1)
    B = np.asarray(states2)

    return np.abs(A.conj() @ B.T) ** 2


print("Calculating exact training kernel...")

K_train = exact_kernel(X_train, X_train)

# Symmetrise to avoid floating-point asymmetry
K_train = (K_train + K_train.T) / 2

K_val_exact = exact_kernel(X_val, X_train)


# --------------------------------------------
# 5. TRAIN FIXED QSVM CLASSIFIER
# --------------------------------------------

classifier = SVC(
    kernel="precomputed",
    C=1.0
)

classifier.fit(K_train, y_train)


# --------------------------------------------
# 6. BUILD NOISE MODEL
# --------------------------------------------

def create_noise_model(gate_error, readout_error):
    noise_model = NoiseModel()

    if gate_error > 0:
        # Separate one- and two-qubit errors
        noise_model.add_all_qubit_quantum_error(
            depolarizing_error(gate_error, 1),
            ["sx", "x"]
        )

        noise_model.add_all_qubit_quantum_error(
            depolarizing_error(gate_error, 2),
            ["cx"]
        )

    if readout_error > 0:
        p = readout_error

        noise_model.add_all_qubit_readout_error(
            ReadoutError([
                [1 - p, p],
                [p, 1 - p]
            ])
        )

    return noise_model


# --------------------------------------------
# 7. COMPUTE-UNCOMPUTE CIRCUIT
# --------------------------------------------

def kernel_circuit(x, y):
    circuit = QuantumCircuit(QUBITS)

    circuit.compose(
        encoding_circuit(x),
        inplace=True
    )

    circuit.compose(
        encoding_circuit(y).inverse(),
        inplace=True
    )

    circuit.measure_all()

    return circuit


# --------------------------------------------
# 8. NOISY VALIDATION KERNEL
# --------------------------------------------

def noisy_validation_kernel(
    X_validation,
    X_training,
    gate_error,
    readout_error,
    seed
):
    noise_model = create_noise_model(
        gate_error,
        readout_error
    )

    simulator = AerSimulator(
        noise_model=noise_model,
        seed_simulator=seed
    )

    circuits = [
        kernel_circuit(x, y)
        for x in X_validation
        for y in X_training
    ]

    compiled = transpile(
        circuits,
        simulator,
        basis_gates=["rz", "sx", "x", "cx"],
        optimization_level=0,
        seed_transpiler=seed
    )

    probabilities = []

    for start in range(0, len(compiled), BATCH_SIZE):
        batch = compiled[start:start + BATCH_SIZE]

        result = simulator.run(
            batch,
            shots=SHOTS
        ).result()

        for index in range(len(batch)):
            counts = result.get_counts(index)

            zero_count = counts.get(
                "0" * QUBITS,
                0
            )

            probabilities.append(
                zero_count / SHOTS
            )

    return np.asarray(probabilities).reshape(
        len(X_validation),
        len(X_training)
    )


# --------------------------------------------
# 9. EVALUATION
# --------------------------------------------

def evaluate(predictions):
    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(y_val, predictions)
        ),
        "precision": float(
            precision_score(
                y_val, predictions, zero_division=0
            )
        ),
        "sensitivity": float(
            recall_score(
                y_val, predictions, zero_division=0
            )
        ),
        "specificity": float(
            tn / (tn + fp) if tn + fp else 0
        ),
        "f1_score": float(
            f1_score(
                y_val, predictions, zero_division=0
            )
        ),
        "mcc": float(
            matthews_corrcoef(y_val, predictions)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


# --------------------------------------------
# 10. IDEAL REFERENCE RESULTS
# --------------------------------------------

ideal_predictions = classifier.predict(K_val_exact)

ideal_metrics = evaluate(ideal_predictions)

print("\nExact ideal-kernel baseline:")
print(ideal_metrics)


# --------------------------------------------
# 11. RUN ALL NOISE CONFIGURATIONS
# --------------------------------------------

results = []

for experiment in EXPERIMENTS:
    exp_id = experiment["id"]

    print(f"\nRunning {exp_id}...")

    start = time.perf_counter()

    K_val_noisy = noisy_validation_kernel(
        X_val,
        X_train,
        experiment["gate"],
        experiment["readout"],
        SEED
    )

    predictions = classifier.predict(
        K_val_noisy
    )

    elapsed = time.perf_counter() - start

    metrics = evaluate(predictions)

    kernel_mae = float(
        np.mean(
            np.abs(K_val_noisy - K_val_exact)
        )
    )

    row = {
        "experiment": exp_id,
        "gate_error": experiment["gate"],
        "readout_error": experiment["readout"],
        "shots": SHOTS,
        "kernel_mae": kernel_mae,
        "simulation_seconds": elapsed,
        **metrics
    }

    results.append(row)

    pd.DataFrame({
        "actual": y_val,
        "predicted": predictions
    }).to_csv(
        OUT_DIR / f"{exp_id}_predictions.csv",
        index=False
    )

    pd.DataFrame(results).to_csv(
        OUT_DIR / "noise_results.csv",
        index=False
    )

    print(
        f"Accuracy={metrics['accuracy']:.4f}, "
        f"Sensitivity={metrics['sensitivity']:.4f}, "
        f"Kernel MAE={kernel_mae:.4f}"
    )


# --------------------------------------------
# 12. SAVE METADATA
# --------------------------------------------

metadata = {
    "experiment_type": "inference_noise_robustness",
    "model": "fixed_precomputed_kernel_SVC",
    "qubits": QUBITS,
    "train_samples": len(X_train),
    "validation_samples": len(X_val),
    "shots": SHOTS,
    "seed": SEED,
    "ideal_reference": ideal_metrics,
    "note": (
        "Training kernel is exact. Only validation "
        "kernel is estimated with noisy finite shots."
    )
}

with open(
    OUT_DIR / "experiment_metadata.json",
    "w"
) as file:
    json.dump(metadata, file, indent=4)

print("\nNoise experiments completed.")
print(pd.DataFrame(results).to_string(index=False))
