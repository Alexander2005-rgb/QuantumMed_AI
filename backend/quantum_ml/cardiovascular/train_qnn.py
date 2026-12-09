
import json
import time
import random
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import pennylane as qml
import torch
import torch.nn as nn

from torch.utils.data import (
    TensorDataset,
    DataLoader
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    brier_score_loss,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)

from qnn_model import CardiovascularQNN


# ========================================
# 1. CONFIGURATION
# ========================================

ROOT = Path(__file__).resolve().parents[3]

QSVM_DIR = (
    ROOT / "research" / "results"
    / "cardiovascular" / "qsvm"
)

VQC_DIR = (
    ROOT / "research" / "results"
    / "cardiovascular" / "vqc"
)

RESULT_DIR = (
    ROOT / "research" / "results"
    / "cardiovascular" / "qnn"
)

MODEL_DIR = (
    ROOT / "artifacts" / "cardiovascular"
    / "quantum_models"
)

FIGURE_DIR = RESULT_DIR / "figures"

for directory in [
    RESULT_DIR,
    MODEL_DIR,
    FIGURE_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

CHECKPOINT_PATH = (
    MODEL_DIR
    / "cardiovascular_qnn_best.pth"
)

TRAIN_PATH = (
    QSVM_DIR
    / "quantum_train_subset.csv"
)

VAL_PATH = (
    QSVM_DIR
    / "quantum_validation_subset.csv"
)

SEED = 42
NUM_QUBITS = 4
NUM_LAYERS = 2

EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 0.01
PATIENCE = 10

THRESHOLD = 0.5
TARGET = "cardio"

DEVICE = torch.device("cpu")

FEATURE_COLUMNS = [
    f"q_feature_{i}"
    for i in range(NUM_QUBITS)
]


# ========================================
# 2. REPRODUCIBILITY
# ========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("Training device:", DEVICE)


# ========================================
# 3. LOAD MATCHED DATASETS
# ========================================

train_df = pd.read_csv(TRAIN_PATH)

val_df = pd.read_csv(VAL_PATH)

required_columns = set(
    FEATURE_COLUMNS
    + [TARGET, "source_row_index"]
)

for df in [train_df, val_df]:

    if not required_columns.issubset(
        df.columns
    ):

        raise ValueError(
            "Required quantum columns missing"
        )

    if not df["source_row_index"].is_unique:

        raise ValueError(
            "Duplicate source row indices"
        )

    if set(df[TARGET].unique()) != {0, 1}:

        raise ValueError(
            "Both binary classes are required"
        )

    values = df[
        FEATURE_COLUMNS
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():

        raise ValueError(
            "Non-finite quantum features"
        )

    if (
        values.min() < -1e-8
        or values.max() > np.pi + 1e-8
    ):

        raise ValueError(
            "Expected angles in [0, pi]"
        )

if len(train_df) != 200 or len(val_df) != 100:

    raise ValueError(
        "Expected matched 200/100 subsets"
    )

# Verify VQC was trained on these same files.
train_hash = hashlib.sha256(
    TRAIN_PATH.read_bytes()
).hexdigest()

val_hash = hashlib.sha256(
    VAL_PATH.read_bytes()
).hexdigest()

with open(
    VQC_DIR / "experiment_metadata.json",
    encoding="utf-8"
) as file:

    vqc_metadata = json.load(file)

if (
    vqc_metadata["train_subset_sha256"]
    != train_hash
    or vqc_metadata["validation_subset_sha256"]
    != val_hash
):

    raise ValueError(
        "QSVM/VQC subset files have changed"
    )

X_train = train_df[
    FEATURE_COLUMNS
].to_numpy(dtype=np.float32)

y_train = train_df[
    TARGET
].to_numpy(dtype=np.float32)

X_val = val_df[
    FEATURE_COLUMNS
].to_numpy(dtype=np.float32)

y_val = val_df[
    TARGET
].to_numpy(dtype=np.float32)

print("Training samples:", len(X_train))

print("Validation samples:", len(X_val))

print("Quantum features:", X_train.shape[1])


# ========================================
# 4. CREATE DATA LOADERS
# ========================================

train_dataset = TensorDataset(

    torch.from_numpy(X_train),

    torch.from_numpy(y_train)
)

val_dataset = TensorDataset(

    torch.from_numpy(X_val),

    torch.from_numpy(y_val)
)

generator = torch.Generator()

generator.manual_seed(SEED)

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    generator=generator,

    num_workers=0
)

val_loader = DataLoader(

    val_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False,

    num_workers=0
)


# ========================================
# 5. INITIALISE MODEL
# ========================================

model = CardiovascularQNN(

    num_qubits=NUM_QUBITS,

    num_layers=NUM_LAYERS

).to(DEVICE)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(

    model.parameters(),

    lr=LEARNING_RATE
)

quantum_parameters = sum(

    p.numel()

    for p in model.quantum_layer.parameters()

    if p.requires_grad
)

total_parameters = sum(

    p.numel()

    for p in model.parameters()

    if p.requires_grad
)

print(
    "Quantum parameters:",
    quantum_parameters
)

print(
    "Total parameters:",
    total_parameters
)


# ========================================
# 6. TRAIN ONE EPOCH
# ========================================

def train_one_epoch():

    model.train()

    total_loss = 0.0
    total = 0
    correct = 0

    for features, labels in train_loader:

        features = features.to(DEVICE)

        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        logits = model(features)

        loss = criterion(logits, labels)

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite training loss"
            )

        loss.backward()

        optimizer.step()

        probabilities = torch.sigmoid(
            logits.detach()
        )

        predicted = (
            probabilities >= THRESHOLD
        ).float()

        total_loss += (
            loss.item() * len(labels)
        )

        correct += (
            predicted == labels
        ).sum().item()

        total += len(labels)

    return (
        total_loss / total,
        correct / total
    )


# ========================================
# 7. VALIDATION FUNCTION
# ========================================

def validate():

    model.eval()

    total_loss = 0.0
    total = 0

    probability_batches = []

    label_batches = []

    with torch.no_grad():

        for features, labels in val_loader:

            features = features.to(DEVICE)

            labels = labels.to(DEVICE)

            logits = model(features)

            loss = criterion(
                logits,
                labels
            )

            probabilities = torch.sigmoid(
                logits
            )

            total_loss += (
                loss.item() * len(labels)
            )

            total += len(labels)

            probability_batches.append(
                probabilities.cpu().numpy()
            )

            label_batches.append(
                labels.cpu().numpy()
            )

    probabilities = np.concatenate(
        probability_batches
    )

    actual = np.concatenate(
        label_batches
    ).astype(int)

    predicted = (
        probabilities >= THRESHOLD
    ).astype(int)

    accuracy = accuracy_score(
        actual,
        predicted
    )

    auc = roc_auc_score(
        actual,
        probabilities
    )

    return (
        total_loss / total,
        accuracy,
        auc,
        probabilities,
        actual
    )


# ========================================
# 8. TRAINING LOOP
# ========================================

history = []

best_val_loss = float("inf")

best_epoch = 0

no_improvement = 0

start = time.perf_counter()

for epoch in range(1, EPOCHS + 1):

    train_loss, train_accuracy = (
        train_one_epoch()
    )

    (
        val_loss,
        val_accuracy,
        val_auc,
        _,
        _
    ) = validate()

    if not np.isfinite(val_loss):

        raise RuntimeError(
            "Non-finite validation loss"
        )

    history.append({

        "epoch": epoch,

        "train_loss": train_loss,

        "train_accuracy": train_accuracy,

        "validation_loss": val_loss,

        "validation_accuracy": val_accuracy,

        "validation_roc_auc": val_auc
    })

    print(

        f"Epoch [{epoch}/{EPOCHS}] | "

        f"Train Loss: {train_loss:.4f} | "

        f"Val Loss: {val_loss:.4f} | "

        f"Val Acc: {val_accuracy:.4f} | "

        f"Val AUC: {val_auc:.4f}",

        flush=True
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_epoch = epoch

        no_improvement = 0

        torch.save({

            "model_name": "cardiovascular_qnn",

            "model_state_dict": model.state_dict(),

            "num_qubits": NUM_QUBITS,

            "num_layers": NUM_LAYERS,

            "feature_columns": FEATURE_COLUMNS,

            "best_epoch": best_epoch,

            "validation_loss": best_val_loss,

            "quantum_parameters": quantum_parameters,

            "total_parameters": total_parameters,

            "classification_threshold": THRESHOLD,

            "seed": SEED,

            "train_subset_sha256": train_hash,

            "validation_subset_sha256": val_hash,

            "pennylane_version": str(qml.__version__),

            "torch_version": str(torch.__version__),

            "research_only": True

        }, CHECKPOINT_PATH)

        print("Best checkpoint saved.")

    else:

        no_improvement += 1

    pd.DataFrame(history).to_csv(

        RESULT_DIR / "training_history.csv",

        index=False
    )

    if no_improvement >= PATIENCE:

        print(
            f"Early stopping at epoch {epoch}"
        )

        break

training_time = (
    time.perf_counter() - start
)


# ========================================
# 9. LOAD BEST CHECKPOINT
# ========================================

checkpoint = torch.load(

    CHECKPOINT_PATH,

    map_location=DEVICE,

    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

start = time.perf_counter()

(
    val_loss,
    val_accuracy,
    val_auc,
    probabilities,
    actual
) = validate()

evaluation_time = (
    time.perf_counter() - start
)

predicted = (

    probabilities >= THRESHOLD

).astype(int)

tn, fp, fn, tp = confusion_matrix(

    actual,

    predicted,

    labels=[0, 1]

).ravel()


# ========================================
# 10. EVALUATION METRICS
# ========================================

metrics = {

    "model": "pennylane_qnn",

    "accuracy": float(
        accuracy_score(actual, predicted)
    ),

    "precision": float(
        precision_score(
            actual,
            predicted,
            zero_division=0
        )
    ),

    "sensitivity": float(
        recall_score(
            actual,
            predicted,
            zero_division=0
        )
    ),

    "specificity": float(
        tn / (tn + fp)
        if tn + fp else 0
    ),

    "f1_score": float(
        f1_score(
            actual,
            predicted,
            zero_division=0
        )
    ),

    "roc_auc": float(val_auc),

    "average_precision": float(
        average_precision_score(
            actual,
            probabilities
        )
    ),

    "mcc": float(
        matthews_corrcoef(
            actual,
            predicted
        )
    ),

    "brier_score": float(
        brier_score_loss(
            actual,
            probabilities
        )
    ),

    "validation_loss": float(val_loss),

    "true_negative": int(tn),

    "false_positive": int(fp),

    "false_negative": int(fn),

    "true_positive": int(tp),

    "best_epoch": best_epoch,

    "epochs_completed": len(history),

    "quantum_parameters": quantum_parameters,

    "total_parameters": total_parameters,

    "training_time_seconds": training_time,

    "validation_evaluation_seconds": evaluation_time,

    "train_samples": len(X_train),

    "validation_samples": len(X_val),

    "feature_count": NUM_QUBITS,

    "num_qubits": NUM_QUBITS,

    "threshold": THRESHOLD,

    "seed": SEED,

    "test_set_used": False,

    "research_only": True
}

with open(

    RESULT_DIR / "validation_metrics.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# ========================================
# 11. SAVE PREDICTIONS
# ========================================

pd.DataFrame({

    "source_row_index": val_df[
        "source_row_index"
    ].to_numpy(),

    "actual": actual,

    "predicted": predicted,

    "positive_probability": probabilities

}).to_csv(

    RESULT_DIR / "validation_predictions.csv",

    index=False
)


# ========================================
# 12. TRAINING LOSS GRAPH
# ========================================

history_df = pd.DataFrame(history)

plt.figure(figsize=(9, 5))

plt.plot(

    history_df["epoch"],

    history_df["train_loss"],

    label="Training Loss"
)

plt.plot(

    history_df["epoch"],

    history_df["validation_loss"],

    label="Validation Loss"
)

plt.axvline(

    best_epoch,

    linestyle="--",

    label="Best Epoch"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Cardiovascular QNN Training Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(

    FIGURE_DIR / "training_loss.png",

    dpi=300
)

plt.close()


# ========================================
# 13. ACCURACY GRAPH
# ========================================

plt.figure(figsize=(9, 5))

plt.plot(

    history_df["epoch"],

    history_df["train_accuracy"],

    label="Training Accuracy"
)

plt.plot(

    history_df["epoch"],

    history_df["validation_accuracy"],

    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Cardiovascular QNN Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(

    FIGURE_DIR / "training_accuracy.png",

    dpi=300
)

plt.close()


# ========================================
# 14. CONFUSION MATRIX
# ========================================

fig, ax = plt.subplots(figsize=(6, 5))

ConfusionMatrixDisplay(

    confusion_matrix=confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ),

    display_labels=[
        "Negative",
        "Positive"
    ]

).plot(

    ax=ax,

    cmap="Blues",

    colorbar=False
)

ax.set_title(
    "Cardiovascular QNN Confusion Matrix"
)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR / "confusion_matrix.png",

    dpi=300
)

plt.close(fig)


# ========================================
# 15. COMPARE PREVIOUS QUANTUM MODELS
# ========================================

previous_results = pd.read_csv(

    VQC_DIR / "model_comparison.csv"
)

comparison = pd.concat(

    [
        previous_results,
        pd.DataFrame([metrics])
    ],

    ignore_index=True
)

comparison = comparison.sort_values(

    "roc_auc",

    ascending=False

).reset_index(drop=True)

comparison.to_csv(

    RESULT_DIR / "model_comparison.csv",

    index=False
)


# ========================================
# 16. COMBINED ROC CURVES
# ========================================

prediction_paths = {

    "QSVM": (
        QSVM_DIR / "predictions"
        / "qsvm_predictions.csv"
    ),

    "Classical SVM": (
        QSVM_DIR / "predictions"
        / "matched_classical_svm_predictions.csv"
    ),

    "VQC": (
        VQC_DIR / "validation_predictions.csv"
    )
}

all_probabilities = {

    "PennyLane QNN": probabilities
}

for name, path in prediction_paths.items():

    baseline = pd.read_csv(path)

    aligned = baseline.set_index(

        "source_row_index",

        verify_integrity=True

    ).loc[val_df["source_row_index"]]

    if not np.array_equal(

        aligned["actual"].to_numpy(),

        actual
    ):

        raise ValueError(
            f"Validation label mismatch: {name}"
        )

    all_probabilities[name] = aligned[
        "positive_probability"
    ].to_numpy()

plt.figure(figsize=(9, 6))

for name, scores in all_probabilities.items():

    fpr, tpr, _ = roc_curve(
        actual,
        scores
    )

    auc = roc_auc_score(
        actual,
        scores
    )

    plt.plot(

        fpr,

        tpr,

        label=f"{name} (AUC={auc:.4f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title(
    "Cardiovascular Quantum Models ROC Comparison"
)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    FIGURE_DIR / "roc_comparison.png",

    dpi=300
)

plt.close()


# ========================================
# 17. METRIC COMPARISON GRAPH
# ========================================

ax = comparison.set_index("model")[[

    "accuracy",

    "precision",

    "sensitivity",

    "specificity",

    "f1_score",

    "roc_auc"

]].plot(

    kind="bar",

    figsize=(13, 6),

    rot=15
)

ax.set_ylim(0, 1)

ax.set_ylabel("Validation Score")

ax.set_title(
    "Cardiovascular Quantum ML Comparison"
)

ax.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(

    FIGURE_DIR / "metric_comparison.png",

    dpi=300
)

plt.close()


# ========================================
# 18. EXPERIMENT METADATA
# ========================================

metadata = {

    "experiment": "Cardiovascular PennyLane QNN",

    "num_qubits": NUM_QUBITS,

    "num_layers": NUM_LAYERS,

    "embedding": "AngleEmbedding",

    "rotation": "Y",

    "ansatz": "StronglyEntanglingLayers",

    "measurement": "Pauli-Z expectation",

    "simulator": "default.qubit",

    "shots": None,

    "differentiation": "backprop",

    "optimizer": "Adam",

    "learning_rate": LEARNING_RATE,

    "batch_size": BATCH_SIZE,

    "max_epochs": EPOCHS,

    "early_stopping_patience": PATIENCE,

    "feature_columns": FEATURE_COLUMNS,

    "seed": SEED,

    "train_subset_sha256": train_hash,

    "validation_subset_sha256": val_hash,

    "pennylane_version": str(qml.__version__),

    "torch_version": str(torch.__version__),

    "matched_qsvm_vqc_subsets": True,

    "test_set_used": False,

    "research_only": True
}

with open(

    RESULT_DIR / "experiment_metadata.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


# ========================================
# 19. FINAL SUMMARY
# ========================================

print("\nCARDIOVASCULAR QNN VALIDATION RESULTS")

for key, value in metrics.items():

    if isinstance(value, float):

        print(f"{key}: {value:.4f}")

    else:

        print(f"{key}: {value}")

print("\nQUANTUM MODEL COMPARISON")

print(

    comparison[[

        "model",

        "accuracy",

        "sensitivity",

        "specificity",

        "f1_score",

        "roc_auc",

        "training_time_seconds"

    ]].to_string(index=False)
)

print("\nModel saved:", CHECKPOINT_PATH)

print("Results saved:", RESULT_DIR)

print("\nQNN training completed successfully.")
