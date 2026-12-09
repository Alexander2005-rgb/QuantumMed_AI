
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
    roc_curve,
    precision_recall_curve
)

from hybrid_model import (
    CardiovascularHybridClassifier
)


# ============================================
# 1. CONFIGURATION
# ============================================

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = (
    ROOT / "datasets" / "processed"
    / "cardiovascular" / "classical"
)

MODEL_DIR = (
    ROOT / "artifacts" / "cardiovascular"
    / "quantum_models"
)

RESULT_DIR = (
    ROOT / "research" / "results"
    / "cardiovascular" / "hybrid"
)

DNN_DIR = (
    ROOT / "research" / "results"
    / "cardiovascular" / "dnn"
)

FIGURE_DIR = RESULT_DIR / "figures"

for directory in [
    MODEL_DIR,
    RESULT_DIR,
    FIGURE_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

CHECKPOINT_PATH = (
    MODEL_DIR
    / "cardiovascular_hybrid_best.pth"
)

TRAIN_PATH = DATA_DIR / "cardio_train.csv"
VAL_PATH = DATA_DIR / "cardio_validation.csv"

SEED = 42
NUM_QUBITS = 4
NUM_LAYERS = 2

EPOCHS = 50
BATCH_SIZE = 128
LEARNING_RATE = 0.001
PATIENCE = 10

THRESHOLD = 0.5
TARGET = "cardio"

DEVICE = torch.device("cpu")


# ============================================
# 2. REPRODUCIBILITY
# ============================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("Training device:", DEVICE)


# ============================================
# 3. LOAD DATASETS
# ============================================

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)

feature_columns = [
    col for col in train_df.columns
    if col != TARGET
]

val_columns = [
    col for col in val_df.columns
    if col != TARGET
]

if feature_columns != val_columns:

    raise ValueError(
        "Training/validation feature order mismatch"
    )

if len(feature_columns) != 16:

    raise ValueError(
        "Expected 16 classical input features"
    )

for df in [train_df, val_df]:

    if set(df[TARGET].unique()) != {0, 1}:

        raise ValueError(
            "Expected both binary target classes"
        )

X_train = train_df[
    feature_columns
].to_numpy(dtype=np.float32)

y_train = train_df[
    TARGET
].to_numpy(dtype=np.float32)

X_val = val_df[
    feature_columns
].to_numpy(dtype=np.float32)

y_val = val_df[
    TARGET
].to_numpy(dtype=np.float32)

if not (
    np.isfinite(X_train).all()
    and np.isfinite(X_val).all()
):

    raise ValueError(
        "Non-finite input features detected"
    )

train_hash = hashlib.sha256(
    TRAIN_PATH.read_bytes()
).hexdigest()

val_hash = hashlib.sha256(
    VAL_PATH.read_bytes()
).hexdigest()

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Input features:", len(feature_columns))


# ============================================
# 4. CREATE DATA LOADERS
# ============================================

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


# ============================================
# 5. INITIALISE HYBRID MODEL
# ============================================

model = CardiovascularHybridClassifier(

    input_features=len(feature_columns),

    num_qubits=NUM_QUBITS,

    num_layers=NUM_LAYERS

).to(DEVICE)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(

    model.parameters(),

    lr=LEARNING_RATE
)

total_parameters = sum(

    p.numel()

    for p in model.parameters()

    if p.requires_grad
)

quantum_parameters = sum(

    p.numel()

    for p in model.quantum_layer.parameters()

    if p.requires_grad
)

classical_parameters = (
    total_parameters - quantum_parameters
)

print("Total parameters:", total_parameters)
print("Quantum parameters:", quantum_parameters)


# ============================================
# 6. TRAINING FUNCTION
# ============================================

def train_one_epoch():

    model.train()

    total_loss = 0.0
    total = 0
    correct = 0

    for batch_index, (features, labels) in enumerate(
        train_loader,
        start=1
    ):

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(features)

        loss = criterion(
            logits,
            labels
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite training loss"
            )

        loss.backward()

        optimizer.step()

        probabilities = torch.sigmoid(
            logits.detach()
        )

        predictions = (
            probabilities >= THRESHOLD
        ).float()

        total_loss += (
            loss.item() * len(labels)
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += len(labels)

        # Display progress within each epoch.
        if (
            batch_index % 100 == 0
            or batch_index == len(train_loader)
        ):

            print(
                f"Batch {batch_index}/"
                f"{len(train_loader)} | "
                f"Loss: {total_loss / total:.4f}",
                flush=True
            )

    return (
        total_loss / total,
        correct / total
    )


# ============================================
# 7. VALIDATION FUNCTION
# ============================================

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

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite validation loss"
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

    return {

        "loss": total_loss / total,

        "accuracy": float(
            accuracy_score(
                actual,
                predicted
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                actual,
                probabilities
            )
        ),

        "probabilities": probabilities,

        "actual": actual
    }


# ============================================
# 8. TRAINING LOOP
# ============================================

history = []

best_val_loss = float("inf")
best_epoch = 0
no_improvement = 0

start = time.perf_counter()

for epoch in range(1, EPOCHS + 1):

    epoch_start = time.perf_counter()

    print(
        f"\nStarting epoch {epoch}/{EPOCHS}",
        flush=True
    )

    train_loss, train_accuracy = (
        train_one_epoch()
    )

    validation = validate()

    val_loss = validation["loss"]

    epoch_time = (
        time.perf_counter() - epoch_start
    )

    history.append({

        "epoch": epoch,

        "train_loss": train_loss,

        "train_accuracy": train_accuracy,

        "validation_loss": val_loss,

        "validation_accuracy": (
            validation["accuracy"]
        ),

        "validation_roc_auc": (
            validation["roc_auc"]
        ),

        "epoch_time_seconds": epoch_time
    })

    print(

        f"Epoch [{epoch}/{EPOCHS}] | "

        f"Train Loss: {train_loss:.4f} | "

        f"Val Loss: {val_loss:.4f} | "

        f"Val Acc: {validation['accuracy']:.4f} | "

        f"Val AUC: {validation['roc_auc']:.4f} | "

        f"Time: {epoch_time:.2f}s",

        flush=True
    )

    # Save best validation checkpoint.
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_epoch = epoch

        no_improvement = 0

        torch.save({

            "model_name": "cardiovascular_hybrid",

            "model_state_dict": (
                model.state_dict()
            ),

            "input_features": len(
                feature_columns
            ),

            "num_qubits": NUM_QUBITS,

            "num_layers": NUM_LAYERS,

            "feature_columns": feature_columns,

            "best_epoch": best_epoch,

            "validation_loss": best_val_loss,

            "total_parameters": total_parameters,

            "quantum_parameters": quantum_parameters,

            "classification_threshold": THRESHOLD,

            "train_sha256": train_hash,

            "validation_sha256": val_hash,

            "seed": SEED,

            "pennylane_version": str(
                qml.__version__
            ),

            "torch_version": str(
                torch.__version__
            ),

            "research_only": True

        }, CHECKPOINT_PATH)

        print("Best hybrid checkpoint saved.")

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


# ============================================
# 9. LOAD BEST CHECKPOINT
# ============================================

checkpoint = torch.load(

    CHECKPOINT_PATH,

    map_location=DEVICE,

    weights_only=True
)

model.load_state_dict(

    checkpoint["model_state_dict"]
)

start = time.perf_counter()

validation = validate()

evaluation_time = (
    time.perf_counter() - start
)

actual = validation["actual"]

probabilities = validation["probabilities"]

predicted = (

    probabilities >= THRESHOLD

).astype(int)

tn, fp, fn, tp = confusion_matrix(

    actual,

    predicted,

    labels=[0, 1]

).ravel()


# ============================================
# 10. EVALUATION METRICS
# ============================================

metrics = {

    "model": "hybrid_cqc",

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

    "roc_auc": validation["roc_auc"],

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

    "validation_loss": validation["loss"],

    "true_negative": int(tn),
    "false_positive": int(fp),
    "false_negative": int(fn),
    "true_positive": int(tp),

    "best_epoch": best_epoch,

    "epochs_completed": len(history),

    "parameter_count": total_parameters,

    "classical_parameters": classical_parameters,

    "quantum_parameters": quantum_parameters,

    "training_time_seconds": training_time,

    "validation_evaluation_seconds": evaluation_time,

    "train_samples": len(X_train),

    "validation_samples": len(X_val),

    "feature_count": len(feature_columns),

    "num_qubits": NUM_QUBITS,

    "threshold": THRESHOLD,

    "device": str(DEVICE),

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


# ============================================
# 11. SAVE VALIDATION PREDICTIONS
# ============================================

pd.DataFrame({

    "sample_index": np.arange(len(actual)),

    "actual": actual,

    "predicted": predicted,

    "positive_probability": probabilities

}).to_csv(

    RESULT_DIR / "validation_predictions.csv",

    index=False
)


# ============================================
# 12. TRAINING GRAPHS
# ============================================

history_df = pd.DataFrame(history)

for metric in ["loss", "accuracy"]:

    plt.figure(figsize=(9, 5))

    plt.plot(

        history_df["epoch"],

        history_df[f"train_{metric}"],

        label=f"Training {metric}"
    )

    plt.plot(

        history_df["epoch"],

        history_df[f"validation_{metric}"],

        label=f"Validation {metric}"
    )

    plt.axvline(

        best_epoch,

        linestyle="--",

        label="Best checkpoint"
    )

    plt.xlabel("Epoch")

    plt.ylabel(metric.capitalize())

    plt.title(
        f"Hybrid Cardiovascular Model - {metric}"
    )

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        FIGURE_DIR / f"training_{metric}.png",

        dpi=300
    )

    plt.close()


# ============================================
# 13. CONFUSION MATRIX
# ============================================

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
    "Hybrid Cardiovascular Confusion Matrix"
)

fig.tight_layout()

fig.savefig(

    FIGURE_DIR / "confusion_matrix.png",

    dpi=300
)

plt.close(fig)


# ============================================
# 14. LOAD CLASSICAL DNN RESULTS
# ============================================

with open(

    DNN_DIR / "validation_metrics.json",

    encoding="utf-8"

) as file:

    dnn_metrics = json.load(file)

dnn_predictions = pd.read_csv(

    DNN_DIR / "validation_predictions.csv"
)

dnn_predictions = dnn_predictions.set_index(

    "sample_index",

    verify_integrity=True

).loc[np.arange(len(actual))]

if not np.array_equal(

    dnn_predictions["actual"].to_numpy(),

    actual
):

    raise ValueError(
        "DNN and hybrid validation labels differ"
    )

if (
    dnn_metrics["train_samples"] != len(X_train)
    or dnn_metrics["validation_samples"] != len(X_val)
    or dnn_metrics["feature_count"] != len(feature_columns)
):

    raise ValueError(
        "DNN and hybrid experiment sizes differ"
    )

dnn_probabilities = dnn_predictions[
    "positive_probability"
].to_numpy()


# ============================================
# 15. MODEL COMPARISON
# ============================================

comparison = pd.DataFrame([

    dnn_metrics,

    metrics
])

comparison.to_csv(

    RESULT_DIR / "model_comparison.csv",

    index=False
)

ax = comparison.set_index("model")[[

    "accuracy",

    "precision",

    "sensitivity",

    "specificity",

    "f1_score",

    "roc_auc"

]].plot(

    kind="bar",

    figsize=(12, 6),

    rot=0
)

ax.set_ylim(0, 1)

ax.set_ylabel("Validation Score")

ax.set_title(
    "Classical DNN vs Hybrid Quantum-Classical Model"
)

ax.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(

    FIGURE_DIR / "model_comparison.png",

    dpi=300
)

plt.close()


# ============================================
# 16. ROC AND PRECISION-RECALL COMPARISON
# ============================================

model_scores = {

    "Classical DNN": dnn_probabilities,

    "Hybrid CQC": probabilities
}

plt.figure(figsize=(8, 6))

for name, scores in model_scores.items():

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

plt.title("Classical vs Hybrid ROC Curve")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    FIGURE_DIR / "roc_comparison.png",

    dpi=300
)

plt.close()


plt.figure(figsize=(8, 6))

for name, scores in model_scores.items():

    precision, recall, _ = (
        precision_recall_curve(
            actual,
            scores
        )
    )

    ap = average_precision_score(
        actual,
        scores
    )

    plt.plot(

        recall,

        precision,

        label=f"{name} (AP={ap:.4f})"
    )

plt.xlabel("Recall")

plt.ylabel("Precision")

plt.title(
    "Classical vs Hybrid Precision-Recall Curve"
)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    FIGURE_DIR / "pr_comparison.png",

    dpi=300
)

plt.close()


# ============================================
# 17. EXPERIMENT METADATA
# ============================================

metadata = {

    "experiment": "Cardiovascular Hybrid CQC",

    "architecture": "Classical-Quantum-Classical",

    "input_features": len(feature_columns),

    "num_qubits": NUM_QUBITS,

    "num_layers": NUM_LAYERS,

    "embedding": "AngleEmbedding-Y",

    "ansatz": "StronglyEntanglingLayers",

    "measurement": "Pauli-Z expectation",

    "simulator": "default.qubit",

    "shots": None,

    "differentiation": "backprop",

    "optimizer": "Adam",

    "learning_rate": LEARNING_RATE,

    "batch_size": BATCH_SIZE,

    "max_epochs": EPOCHS,

    "patience": PATIENCE,

    "seed": SEED,

    "train_sha256": train_hash,

    "validation_sha256": val_hash,

    "feature_columns": feature_columns,

    "pennylane_version": str(qml.__version__),

    "torch_version": str(torch.__version__),

    "device": str(DEVICE),

    "selection_criterion": "validation_loss",

    "checkpoint_sha256": hashlib.sha256(

        CHECKPOINT_PATH.read_bytes()

    ).hexdigest(),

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


# ============================================
# 18. FINAL SUMMARY
# ============================================

print("\n" + "=" * 50)

print("HYBRID CARDIOVASCULAR VALIDATION RESULTS")

print("=" * 50)

for key, value in metrics.items():

    if isinstance(value, float):

        print(f"{key}: {value:.4f}")

    else:

        print(f"{key}: {value}")

print("\nCLASSICAL VS HYBRID COMPARISON")

print(

    comparison[[

        "model",

        "accuracy",

        "sensitivity",

        "specificity",

        "f1_score",

        "roc_auc",

        "parameter_count",

        "training_time_seconds"

    ]].to_string(index=False)
)

print("\nCheckpoint:", CHECKPOINT_PATH)

print("Results:", RESULT_DIR)

print("\nHybrid model training completed.")
