
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from qiskit.circuit.library import zz_feature_map, real_amplitudes
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.optimizers import COBYLA
from qiskit_machine_learning.primitives import QMLSampler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = ROOT / "datasets" / "processed" / "quantum" / "experiment_001"

MODEL_DIR = ROOT / "artifacts" / "quantum_models"

RESULT_DIR = ROOT / "research" / "results" / "quantum" / "vqc"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. EXPERIMENT CONFIGURATION
# --------------------------------------------------

RANDOM_SEED = 42

NUM_QUBITS = 4
NUM_FEATURES = 4

FEATURE_MAP_REPS = 1
ANSATZ_REPS = 1

MAX_ITERATIONS = 30

TRAIN_FILE = DATA_DIR / "quantum_train.csv"
VALIDATION_FILE = DATA_DIR / "quantum_validation.csv"

MODEL_FILE = MODEL_DIR / "vqc_experiment_001.model"


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

def load_data(file_path):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    target_candidates = [
        "diagnosis",
        "target",
        "label"
    ]

    target_column = next(
        (column for column in target_candidates
         if column in df.columns),
        None
    )

    if target_column is None:
        raise ValueError(
            "Target column not found. Expected diagnosis, "
            "target or label."
        )

    feature_columns = [
        column for column in df.select_dtypes(
            include=[np.number]
        ).columns
        if column != target_column
    ]

    if len(feature_columns) != NUM_FEATURES:
        raise ValueError(
            f"Expected {NUM_FEATURES} numeric features, "
            f"but found {len(feature_columns)}: {feature_columns}"
        )

    X = df[feature_columns].to_numpy(dtype=float)
    y = df[target_column].to_numpy(dtype=int)

    if not np.isfinite(X).all():
        raise ValueError("Features contain NaN or infinite values.")

    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("VQC experiment expects binary labels 0 and 1.")

    return X, y, feature_columns


X_train, y_train, feature_columns = load_data(TRAIN_FILE)

X_val, y_val, validation_columns = load_data(VALIDATION_FILE)

if feature_columns != validation_columns:
    raise ValueError("Training and validation feature columns differ.")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Features:", feature_columns)

print("Training class distribution:")
print(pd.Series(y_train).value_counts().sort_index())


# --------------------------------------------------
# 4. CREATE QUANTUM FEATURE MAP
# --------------------------------------------------

feature_map = zz_feature_map(
    feature_dimension=NUM_FEATURES,
    reps=FEATURE_MAP_REPS,
    entanglement="linear"
)


# --------------------------------------------------
# 5. CREATE TRAINABLE QUANTUM ANSATZ
# --------------------------------------------------

ansatz = real_amplitudes(
    num_qubits=NUM_QUBITS,
    reps=ANSATZ_REPS,
    entanglement="linear"
)


# --------------------------------------------------
# 6. CREATE QUANTUM SAMPLER
# --------------------------------------------------

sampler = QMLSampler(shots=None)


# --------------------------------------------------
# 7. TRAINING HISTORY
# --------------------------------------------------

objective_history = []

def training_callback(weights, objective_value):

    objective_history.append(
        float(objective_value)
    )

    iteration = len(objective_history)

    print(
        f"Iteration {iteration}: "
        f"Loss = {objective_value:.6f}"
    )


# --------------------------------------------------
# 8. BUILD VQC CLASSIFIER
# --------------------------------------------------

optimizer = COBYLA(
    maxiter=MAX_ITERATIONS
)

vqc = VQC(
    feature_map=feature_map,
    ansatz=ansatz,
    optimizer=optimizer,
    sampler=sampler,
    loss="cross_entropy",
    callback=training_callback
)


# --------------------------------------------------
# 9. TRAIN MODEL
# --------------------------------------------------

print("\nStarting VQC training...")

start_time = time.time()

vqc.fit(
    X_train,
    y_train
)

training_time = time.time() - start_time

print("\nVQC training completed.")

print(
    f"Training time: {training_time:.2f} seconds"
)


# --------------------------------------------------
# 10. VALIDATION PREDICTIONS
# --------------------------------------------------

raw_predictions = np.asarray(
    vqc.predict(X_val)
)

# Qiskit may return one-hot predictions.
if raw_predictions.ndim == 2:
    y_pred = np.argmax(
        raw_predictions,
        axis=1
    )
else:
    y_pred = raw_predictions.reshape(-1).astype(int)


# --------------------------------------------------
# 11. CLASS PROBABILITY OUTPUT
# --------------------------------------------------

raw_outputs = np.asarray(
    vqc.neural_network.forward(
        X_val,
        vqc.weights
    )
)

y_score = None

if (
    raw_outputs.ndim == 2
    and raw_outputs.shape[1] == 2
):
    y_score = raw_outputs[:, 1]


# --------------------------------------------------
# 12. EVALUATION METRICS
# --------------------------------------------------

tn, fp, fn, tp = confusion_matrix(
    y_val,
    y_pred,
    labels=[0, 1]
).ravel()

specificity = (
    tn / (tn + fp)
    if (tn + fp) > 0
    else 0.0
)

metrics = {
    "model": "VQC",
    "accuracy": float(
        accuracy_score(y_val, y_pred)
    ),
    "precision": float(
        precision_score(
            y_val, y_pred, zero_division=0
        )
    ),
    "sensitivity": float(
        recall_score(
            y_val, y_pred, zero_division=0
        )
    ),
    "specificity": float(specificity),
    "f1_score": float(
        f1_score(
            y_val, y_pred, zero_division=0
        )
    ),
    "roc_auc": (
        float(roc_auc_score(y_val, y_score))
        if y_score is not None
        and len(np.unique(y_val)) == 2
        else None
    ),
    "mcc": float(
        matthews_corrcoef(y_val, y_pred)
    ),
    "true_negative": int(tn),
    "false_positive": int(fp),
    "false_negative": int(fn),
    "true_positive": int(tp),
    "training_time_seconds": float(training_time),
    "num_qubits": NUM_QUBITS,
    "feature_map_reps": FEATURE_MAP_REPS,
    "ansatz_reps": ANSATZ_REPS,
    "optimizer": "COBYLA",
    "max_iterations": MAX_ITERATIONS
}


# --------------------------------------------------
# 13. DISPLAY RESULTS
# --------------------------------------------------

print("\n========== VQC RESULTS ==========")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nClassification Report:")

print(
    classification_report(
        y_val,
        y_pred,
        target_names=["Benign", "Malignant"],
        zero_division=0
    )
)


# --------------------------------------------------
# 14. SAVE TRAINED MODEL
# --------------------------------------------------

vqc.save(str(MODEL_FILE))

print("\nModel saved:", MODEL_FILE)


# --------------------------------------------------
# 15. SAVE METRICS
# --------------------------------------------------

metrics_file = RESULT_DIR / "vqc_metrics.json"

with open(metrics_file, "w") as file:
    json.dump(metrics, file, indent=4)


# --------------------------------------------------
# 16. SAVE PREDICTIONS
# --------------------------------------------------

prediction_data = pd.DataFrame({
    "actual": y_val,
    "predicted": y_pred
})

if y_score is not None:
    prediction_data["malignant_score"] = y_score

prediction_data.to_csv(
    RESULT_DIR / "vqc_predictions.csv",
    index=False
)


# --------------------------------------------------
# 17. SAVE OPTIMISATION HISTORY
# --------------------------------------------------

history_df = pd.DataFrame({
    "iteration": range(1, len(objective_history) + 1),
    "loss": objective_history
})

history_df.to_csv(
    RESULT_DIR / "vqc_training_history.csv",
    index=False
)

print("\nAll VQC experiment files saved successfully.")
