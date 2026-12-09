
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import (
    TensorDataset,
    DataLoader
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from qnn_model import HybridQNN


# -------------------------------------------
# 1. PROJECT CONFIGURATION
# -------------------------------------------

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = (
    ROOT / "datasets" / "processed"
    / "quantum" / "experiment_001"
)

MODEL_DIR = (
    ROOT / "artifacts" / "quantum_models"
)

RESULT_DIR = (
    ROOT / "research" / "results"
    / "pennylane"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
NUM_QUBITS = 4
NUM_LAYERS = 2

EPOCHS = 20
BATCH_SIZE = 8
LEARNING_RATE = 0.01

DEVICE = torch.device("cpu")

MODEL_PATH = (
    MODEL_DIR / "pennylane_qnn_best.pth"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# -------------------------------------------
# 2. LOAD DATASETS
# -------------------------------------------

def load_dataset(filename):

    df = pd.read_csv(
        DATA_DIR / filename
    )

    target = next(
        (
            col for col in [
                "diagnosis", "target", "label"
            ]
            if col in df.columns
        ),
        None
    )

    if target is None:
        raise ValueError(
            "Target column not found"
        )

    feature_columns = [
        col for col in df.select_dtypes(
            include=[np.number]
        ).columns
        if col != target
    ]

    if len(feature_columns) != NUM_QUBITS:
        raise ValueError(
            f"Expected {NUM_QUBITS} features, "
            f"found {len(feature_columns)}"
        )

    X = df[feature_columns].to_numpy(
        dtype=np.float32
    )

    y = df[target].to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(X).all():
        raise ValueError(
            "Dataset contains invalid features"
        )

    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(
            "Targets must be binary: 0 or 1"
        )

    return X, y, feature_columns


X_train, y_train, train_features = load_dataset(
    "quantum_train.csv"
)

X_val, y_val, val_features = load_dataset(
    "quantum_validation.csv"
)

if train_features != val_features:
    raise ValueError(
        "Training and validation features differ"
    )

print("Training samples:", len(y_train))
print("Validation samples:", len(y_val))


# -------------------------------------------
# 3. CREATE PYTORCH DATASETS
# -------------------------------------------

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
    generator=generator
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# -------------------------------------------
# 4. INITIALISE MODEL
# -------------------------------------------

model = HybridQNN(
    num_qubits=NUM_QUBITS,
    num_layers=NUM_LAYERS
).to(DEVICE)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nModel architecture:")
print(model)

print(
    "Trainable parameters:",
    sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
)


# -------------------------------------------
# 5. TRAINING FUNCTION
# -------------------------------------------

def train_one_epoch():

    model.train()

    total_loss = 0.0
    total_samples = 0

    for features, targets in train_loader:

        features = features.to(DEVICE)
        targets = targets.to(DEVICE)

        optimizer.zero_grad()

        logits = model(features)

        loss = criterion(
            logits,
            targets
        )

        loss.backward()
        optimizer.step()

        batch_size = features.shape[0]

        total_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

    return total_loss / total_samples


# -------------------------------------------
# 6. VALIDATION FUNCTION
# -------------------------------------------

def validate():

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_targets = []
    all_probabilities = []

    with torch.no_grad():

        for features, targets in val_loader:

            features = features.to(DEVICE)
            targets = targets.to(DEVICE)

            logits = model(features)

            loss = criterion(
                logits,
                targets
            )

            probabilities = torch.sigmoid(
                logits
            )

            batch_size = features.shape[0]

            total_loss += (
                loss.item() * batch_size
            )

            total_samples += batch_size

            all_targets.extend(
                targets.cpu().numpy().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )

    y_true = np.asarray(
        all_targets,
        dtype=int
    )

    y_prob = np.asarray(
        all_probabilities
    )

    y_pred = (
        y_prob >= 0.5
    ).astype(int)

    return {
        "loss": total_loss / total_samples,
        "accuracy": accuracy_score(
            y_true,
            y_pred
        ),
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob
    }


# -------------------------------------------
# 7. TRAINING LOOP
# -------------------------------------------

history = []

best_val_loss = float("inf")
best_epoch = None

start_time = time.perf_counter()

for epoch in range(1, EPOCHS + 1):

    train_loss = train_one_epoch()

    val_result = validate()

    val_loss = val_result["loss"]
    val_accuracy = val_result["accuracy"]

    history.append({
        "epoch": epoch,
        "train_loss": float(train_loss),
        "validation_loss": float(val_loss),
        "validation_accuracy": float(
            val_accuracy
        )
    })

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_epoch = epoch

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "num_qubits": NUM_QUBITS,
                "num_layers": NUM_LAYERS,
                "feature_columns": train_features,
                "best_epoch": best_epoch,
                "best_validation_loss": float(
                    best_val_loss
                )
            },
            MODEL_PATH
        )


training_time = (
    time.perf_counter() - start_time
)


# -------------------------------------------
# 8. RELOAD BEST MODEL
# -------------------------------------------

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

best_result = validate()

y_true = best_result["y_true"]
y_pred = best_result["y_pred"]
y_prob = best_result["y_prob"]


# -------------------------------------------
# 9. FINAL VALIDATION METRICS
# -------------------------------------------

tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
).ravel()

metrics = {
    "model": "PennyLane Hybrid QNN",
    "accuracy": float(
        accuracy_score(y_true, y_pred)
    ),
    "precision": float(
        precision_score(
            y_true,
            y_pred,
            zero_division=0
        )
    ),
    "sensitivity": float(
        recall_score(
            y_true,
            y_pred,
            zero_division=0
        )
    ),
    "specificity": float(
        tn / (tn + fp)
        if tn + fp else 0
    ),
    "f1_score": float(
        f1_score(
            y_true,
            y_pred,
            zero_division=0
        )
    ),
    "roc_auc": (
        float(
            roc_auc_score(y_true, y_prob)
        )
        if len(np.unique(y_true)) == 2
        else None
    ),
    "training_time_seconds": float(
        training_time
    ),
    "best_epoch": best_epoch,
    "best_validation_loss": float(
        best_val_loss
    ),
    "num_qubits": NUM_QUBITS,
    "num_layers": NUM_LAYERS,
    "train_samples": len(y_train),
    "validation_samples": len(y_val)
}


# -------------------------------------------
# 10. SAVE EXPERIMENT RESULTS
# -------------------------------------------

pd.DataFrame(history).to_csv(
    RESULT_DIR / "qnn_training_history.csv",
    index=False
)

pd.DataFrame({
    "actual": y_true,
    "predicted": y_pred,
    "malignant_probability": y_prob
}).to_csv(
    RESULT_DIR / "qnn_predictions.csv",
    index=False
)

with open(
    RESULT_DIR / "qnn_metrics.json",
    "w"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


print("\n========== QNN RESULTS ==========")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nSaved model:", MODEL_PATH)
print("Saved results:", RESULT_DIR)
