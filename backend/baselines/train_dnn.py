
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix
)

from classical_dnn import ClassicalDNN


# ----------------------------------------
# 1. CONFIGURATION
# ----------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "datasets" / "processed" / "classical"
RESULT_DIR = ROOT / "research" / "results" / "classical_dnn"
MODEL_DIR = ROOT / "artifacts" / "classical_models"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "classical_dnn_best.pth"

SEED = 42
EPOCHS = 20
BATCH_SIZE = 8
LEARNING_RATE = 0.001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ----------------------------------------
# 2. LOAD DATA
# ----------------------------------------

def load_data(filename):
    df = pd.read_csv(DATA_DIR / filename)

    target = next(
        (
            c for c in ["diagnosis", "target", "label"]
            if c in df.columns
        ),
        None
    )

    if target is None:
        raise ValueError("Target column missing")

    feature_cols = [
        c for c in df.select_dtypes(
            include=[np.number]
        ).columns
        if c != target
    ]

    if len(feature_cols) != 30:
        raise ValueError("Expected 30 features")

    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df[target].to_numpy(dtype=np.float32)

    if not np.isfinite(X).all():
        raise ValueError("Invalid feature values")

    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Labels must be 0 or 1")

    return X, y, feature_cols


X_train, y_train, train_columns = load_data(
    "wdbc_train.csv"
)

X_val, y_val, val_columns = load_data(
    "wdbc_validation.csv"
)

if train_columns != val_columns:
    raise ValueError("Feature order mismatch")


# ----------------------------------------
# 3. DATA LOADERS
# ----------------------------------------

generator = torch.Generator().manual_seed(SEED)

train_loader = DataLoader(
    TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train)
    ),
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=generator
)

val_loader = DataLoader(
    TensorDataset(
        torch.from_numpy(X_val),
        torch.from_numpy(y_val)
    ),
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ----------------------------------------
# 4. MODEL
# ----------------------------------------

model = ClassicalDNN(
    input_features=len(train_columns)
)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

parameter_count = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)


# ----------------------------------------
# 5. TRAINING FUNCTION
# ----------------------------------------

def train_epoch():
    model.train()

    total_loss = 0.0
    total_samples = 0

    for X, y in train_loader:
        optimizer.zero_grad()

        logits = model(X)
        loss = criterion(logits, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)
        total_samples += len(y)

    return total_loss / total_samples


# ----------------------------------------
# 6. VALIDATION FUNCTION
# ----------------------------------------

def validate():
    model.eval()

    total_loss = 0.0
    total_samples = 0

    actual = []
    probabilities = []

    with torch.no_grad():
        for X, y in val_loader:
            logits = model(X)
            loss = criterion(logits, y)

            probs = torch.sigmoid(logits)

            total_loss += loss.item() * len(y)
            total_samples += len(y)

            actual.extend(y.numpy().tolist())
            probabilities.extend(probs.numpy().tolist())

    actual = np.asarray(actual, dtype=int)
    probabilities = np.asarray(probabilities)

    predicted = (probabilities >= 0.5).astype(int)

    return {
        "loss": total_loss / total_samples,
        "accuracy": accuracy_score(actual, predicted),
        "actual": actual,
        "predicted": predicted,
        "probabilities": probabilities
    }


# ----------------------------------------
# 7. TRAINING LOOP
# ----------------------------------------

history = []
best_loss = float("inf")
best_epoch = 0

start_time = time.perf_counter()

for epoch in range(1, EPOCHS + 1):
    train_loss = train_epoch()
    validation = validate()

    history.append({
        "epoch": epoch,
        "train_loss": float(train_loss),
        "validation_loss": float(validation["loss"]),
        "validation_accuracy": float(validation["accuracy"])
    })

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train: {train_loss:.4f} | "
        f"Val: {validation['loss']:.4f} | "
        f"Accuracy: {validation['accuracy']:.4f}"
    )

    if validation["loss"] < best_loss:
        best_loss = validation["loss"]
        best_epoch = epoch

        torch.save({
            "model_state_dict": model.state_dict(),
            "input_features": len(train_columns),
            "feature_columns": train_columns,
            "best_epoch": best_epoch
        }, MODEL_PATH)


training_time = time.perf_counter() - start_time


# ----------------------------------------
# 8. RESTORE BEST CHECKPOINT
# ----------------------------------------

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

validation = validate()

y_true = validation["actual"]
y_pred = validation["predicted"]
y_prob = validation["probabilities"]


# ----------------------------------------
# 9. EVALUATION
# ----------------------------------------

tn, fp, fn, tp = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
).ravel()

metrics = {
    "model": "Classical DNN",
    "accuracy": float(accuracy_score(y_true, y_pred)),
    "precision": float(
        precision_score(y_true, y_pred, zero_division=0)
    ),
    "sensitivity": float(
        recall_score(y_true, y_pred, zero_division=0)
    ),
    "specificity": float(
        tn / (tn + fp) if tn + fp else 0
    ),
    "f1_score": float(
        f1_score(y_true, y_pred, zero_division=0)
    ),
    "mcc": float(
        matthews_corrcoef(y_true, y_pred)
    ),
    "roc_auc": (
        float(roc_auc_score(y_true, y_prob))
        if len(np.unique(y_true)) == 2
        else None
    ),
    "training_time_seconds": float(training_time),
    "best_epoch": best_epoch,
    "trainable_parameters": parameter_count,
    "train_samples": len(y_train),
    "validation_samples": len(y_val)
}


# ----------------------------------------
# 10. SAVE RESULTS
# ----------------------------------------

pd.DataFrame(history).to_csv(
    RESULT_DIR / "dnn_training_history.csv",
    index=False
)

pd.DataFrame({
    "actual": y_true,
    "predicted": y_pred,
    "malignant_probability": y_prob
}).to_csv(
    RESULT_DIR / "dnn_predictions.csv",
    index=False
)

with open(
    RESULT_DIR / "dnn_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)

print("\n========== CLASSICAL DNN RESULTS ==========")

for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nSaved model:", MODEL_PATH)
print("Saved results:", RESULT_DIR)
