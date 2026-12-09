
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

from classical_dnn import CardiovascularDNN


# ========================================
# 1. CONFIGURATION
# ========================================

ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = (
    ROOT / "datasets" / "processed"
    / "cardiovascular" / "classical"
)

MODEL_DIR = (
    ROOT / "artifacts" / "cardiovascular"
    / "classical_models"
)

RESULT_DIR = (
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
    MODEL_DIR / "classical_dnn_best.pth"
)

SEED = 42
EPOCHS = 50
BATCH_SIZE = 128
LEARNING_RATE = 0.001
PATIENCE = 10
THRESHOLD = 0.5
TARGET = "cardio"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("Training device:", DEVICE)


# ========================================
# 2. REPRODUCIBILITY
# ========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ========================================
# 3. LOAD DATASETS
# ========================================

train_df = pd.read_csv(
    DATA_DIR / "cardio_train.csv"
)

val_df = pd.read_csv(
    DATA_DIR / "cardio_validation.csv"
)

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
        "Feature order mismatch"
    )

if len(feature_columns) != 16:
    raise ValueError(
        "Expected 16 input features"
    )

for df in [train_df, val_df]:

    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError(
            "Expected binary target classes"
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
        "Non-finite input values detected"
    )

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Features:", len(feature_columns))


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

model = CardiovascularDNN(

    input_features=len(feature_columns)

).to(DEVICE)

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

print("Trainable parameters:", parameter_count)


# ========================================
# 6. TRAINING FUNCTION
# ========================================

def train_one_epoch():

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for features, labels in train_loader:

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        logits = model(features)

        loss = criterion(logits, labels)

        loss.backward()

        optimizer.step()

        probabilities = torch.sigmoid(
            logits.detach()
        )

        predictions = (
            probabilities >= THRESHOLD
        ).float()

        total_loss += (
            loss.item() * labels.size(0)
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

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
    correct = 0
    total = 0

    all_probabilities = []
    all_labels = []

    with torch.no_grad():

        for features, labels in val_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(features)

            loss = criterion(logits, labels)

            probabilities = torch.sigmoid(
                logits
            )

            predictions = (
                probabilities >= THRESHOLD
            ).float()

            total_loss += (
                loss.item() * labels.size(0)
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    probabilities = np.asarray(
        all_probabilities
    )

    labels = np.asarray(
        all_labels,
        dtype=int
    )

    auc = roc_auc_score(
        labels,
        probabilities
    )

    return (
        total_loss / total,
        correct / total,
        auc,
        probabilities,
        labels
    )


# ========================================
# 8. TRAIN MODEL
# ========================================

best_val_loss = float("inf")
best_epoch = 0
epochs_without_improvement = 0

history = []

start_time = time.perf_counter()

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

    history.append({

        "epoch": epoch,

        "train_loss": train_loss,

        "validation_loss": val_loss,

        "train_accuracy": train_accuracy,

        "validation_accuracy": val_accuracy,

        "validation_roc_auc": val_auc
    })

    print(

        f"Epoch [{epoch}/{EPOCHS}] | "

        f"Train Loss: {train_loss:.4f} | "

        f"Val Loss: {val_loss:.4f} | "

        f"Val Acc: {val_accuracy:.4f} | "

        f"Val AUC: {val_auc:.4f}"
    )

    # Save checkpoint with lowest validation loss
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_epoch = epoch

        epochs_without_improvement = 0

        torch.save({

            "model_state_dict": (
                model.state_dict()
            ),

            "model_name": "cardiovascular_dnn",

            "input_features": len(
                feature_columns
            ),

            "feature_columns": feature_columns,

            "best_epoch": best_epoch,

            "validation_loss": best_val_loss,

            "classification_threshold": THRESHOLD,

            "parameter_count": parameter_count,

            "seed": SEED,

            "research_only": True

        }, CHECKPOINT_PATH)

        print("Best checkpoint saved.")

    else:

        epochs_without_improvement += 1

    pd.DataFrame(history).to_csv(

        RESULT_DIR / "training_history.csv",

        index=False
    )

    if epochs_without_improvement >= PATIENCE:

        print(
            f"Early stopping at epoch {epoch}"
        )

        break

training_time = (
    time.perf_counter() - start_time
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

(
    val_loss,
    val_accuracy,
    val_auc,
    probabilities,
    actual
) = validate()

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

    "model": "classical_dnn",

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

    "parameter_count": parameter_count,

    "training_time_seconds": training_time,

    "train_samples": len(X_train),

    "validation_samples": len(X_val),

    "feature_count": len(feature_columns),

    "threshold": THRESHOLD,

    "device": str(DEVICE),

    "test_set_used": False,

    "research_only": True
}

with open(

    RESULT_DIR / "validation_metrics.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(metrics, file, indent=4)


# ========================================
# 11. SAVE PREDICTIONS
# ========================================

pd.DataFrame({

    "sample_index": np.arange(len(actual)),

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

plt.figure(figsize=(8, 5))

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
plt.title("Cardiovascular DNN Training Loss")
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

plt.figure(figsize=(8, 5))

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
plt.title("Cardiovascular DNN Accuracy")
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

cm = confusion_matrix(

    actual,

    predicted,

    labels=[0, 1]
)

fig, ax = plt.subplots(figsize=(6, 5))

ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=["Negative", "Positive"]

).plot(

    ax=ax,

    cmap="Blues",

    colorbar=False
)

ax.set_title("Cardiovascular DNN Confusion Matrix")

fig.tight_layout()

fig.savefig(

    FIGURE_DIR / "confusion_matrix.png",

    dpi=300
)

plt.close(fig)


# ========================================
# 15. ROC CURVE
# ========================================

fpr, tpr, _ = roc_curve(

    actual,

    probabilities
)

plt.figure(figsize=(7, 5))

plt.plot(

    fpr,

    tpr,

    label=f"AUC = {val_auc:.4f}"
)

plt.plot(

    [0, 1],

    [0, 1],

    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Cardiovascular DNN ROC Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(

    FIGURE_DIR / "roc_curve.png",

    dpi=300
)

plt.close()


# ========================================
# 16. PRECISION-RECALL CURVE
# ========================================

precision, recall, _ = precision_recall_curve(

    actual,

    probabilities
)

plt.figure(figsize=(7, 5))

plt.plot(

    recall,

    precision,

    label=(
        f"AP = {metrics['average_precision']:.4f}"
    )
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Cardiovascular DNN PR Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(

    FIGURE_DIR / "precision_recall_curve.png",

    dpi=300
)

plt.close()


# ========================================
# 17. FINAL SUMMARY
# ========================================

print("\n" + "=" * 50)

print("CARDIOVASCULAR DNN VALIDATION RESULTS")

print("=" * 50)

for key, value in metrics.items():

    if isinstance(value, float):

        print(f"{key}: {value:.4f}")

    else:

        print(f"{key}: {value}")

print("\nCheckpoint:", CHECKPOINT_PATH)

print("Results:", RESULT_DIR)

print("Training completed successfully.")
