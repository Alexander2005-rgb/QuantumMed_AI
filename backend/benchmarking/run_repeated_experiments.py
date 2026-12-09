
import json
import random
import sys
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

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0, str(ROOT / "backend" / "baselines")
)
sys.path.insert(
    0, str(ROOT / "backend" / "quantum_ml" / "hybrid")
)

from classical_dnn import ClassicalDNN
from hybrid_model import HybridQuantumClassifier


# ----------------------------------------
# CONFIGURATION
# ----------------------------------------

SEEDS = [11, 22, 33, 44, 55]
EPOCHS = 20
BATCH_SIZE = 8
LEARNING_RATE = 0.001

DATA_DIR = ROOT / "datasets" / "processed" / "classical"

OUT_DIR = ROOT / "research" / "results" / "benchmarking"
RUN_DIR = OUT_DIR / "runs"

RUN_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------------------------
# DATA LOADING
# ----------------------------------------

def load_data(filename):
    df = pd.read_csv(DATA_DIR / filename)

    target = next(
        (c for c in ["diagnosis", "target", "label"]
         if c in df.columns),
        None
    )

    if target is None:
        raise ValueError("Target column missing")

    features = [
        c for c in df.select_dtypes(
            include=[np.number]
        ).columns
        if c != target
    ]

    X = df[features].to_numpy(dtype=np.float32)
    y = df[target].to_numpy(dtype=np.float32)

    if len(features) != 30:
        raise ValueError("Expected 30 input features")

    if not np.isfinite(X).all():
        raise ValueError("Non-finite input features")

    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Labels must be binary")

    return X, y, features


X_train, y_train, train_columns = load_data(
    "wdbc_train.csv"
)

X_val, y_val, val_columns = load_data(
    "wdbc_validation.csv"
)

if train_columns != val_columns:
    raise ValueError("Feature order mismatch")


# ----------------------------------------
# REPRODUCIBILITY
# ----------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ----------------------------------------
# MODEL FACTORY
# ----------------------------------------

def create_model(model_name):

    if model_name == "Classical DNN":
        return ClassicalDNN(
            input_features=30
        )

    if model_name == "Hybrid QNN":
        return HybridQuantumClassifier(
            input_features=30,
            num_qubits=4,
            quantum_layers=2
        )

    raise ValueError(f"Unknown model: {model_name}")


# ----------------------------------------
# VALIDATION
# ----------------------------------------

def validate(model, criterion):

    model.eval()

    with torch.no_grad():
        X = torch.from_numpy(X_val)

        logits = model(X)
        targets = torch.from_numpy(y_val)

        loss = criterion(logits, targets)

        probabilities = (
            torch.sigmoid(logits)
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )

    return float(loss.item()), probabilities


# ----------------------------------------
# METRICS
# ----------------------------------------

def calculate_metrics(probabilities):

    actual = y_val.astype(int)
    predicted = (
        probabilities >= 0.5
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "precision": float(
            precision_score(
                actual, predicted, zero_division=0
            )
        ),
        "sensitivity": float(
            recall_score(
                actual, predicted, zero_division=0
            )
        ),
        "specificity": float(
            tn / (tn + fp) if tn + fp else 0
        ),
        "f1_score": float(
            f1_score(
                actual, predicted, zero_division=0
            )
        ),
        "mcc": float(
            matthews_corrcoef(actual, predicted)
        ),
        "roc_auc": (
            float(roc_auc_score(
                actual, probabilities
            ))
            if len(np.unique(actual)) == 2
            else None
        ),
        "false_negatives": int(fn),
        "false_positives": int(fp)
    }


# ----------------------------------------
# SINGLE TRAINING RUN
# ----------------------------------------

def run_model(model_name, seed):

    set_seed(seed)

    model = create_model(model_name)

    criterion = nn.BCEWithLogitsLoss()

    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(y_train)
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    best_loss = float("inf")
    best_epoch = 0
    best_state = None

    history = []

    start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):

        model.train()

        total_loss = 0.0

        for features, labels in loader:

            optimiser.zero_grad()

            logits = model(features)

            loss = criterion(
                logits, labels
            )

            loss.backward()
            optimiser.step()

            total_loss += (
                loss.item() * len(labels)
            )

        train_loss = total_loss / len(y_train)

        val_loss, _ = validate(
            model, criterion
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss
        })

        if val_loss < best_loss:

            best_loss = val_loss
            best_epoch = epoch

            # Copy parameter values, not references
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in
                model.state_dict().items()
            }

        print(
            f"{model_name} | Seed {seed} | "
            f"Epoch {epoch}/{EPOCHS} | "
            f"Val Loss {val_loss:.4f}"
        )

    training_time = (
        time.perf_counter() - start
    )

    model.load_state_dict(best_state)

    _, probabilities = validate(
        model, criterion
    )

    metrics = calculate_metrics(
        probabilities
    )

    metrics.update({
        "model": model_name,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "training_time_seconds": training_time,
        "trainable_parameters": sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    })

    prefix = (
        "dnn" if model_name == "Classical DNN"
        else "hybrid"
    )

    run_name = f"{prefix}_seed_{seed}"

    pd.DataFrame(history).to_csv(
        RUN_DIR / f"{run_name}_history.csv",
        index=False
    )

    pd.DataFrame({
        "sample_index": np.arange(len(y_val)),
        "actual": y_val.astype(int),
        "predicted": (
            probabilities >= 0.5
        ).astype(int),
        "malignant_probability": probabilities
    }).to_csv(
        RUN_DIR / f"{run_name}_predictions.csv",
        index=False
    )

    torch.save(
        {
            "model_state_dict": best_state,
            "model_name": model_name,
            "seed": seed,
            "best_epoch": best_epoch,
            "feature_columns": train_columns
        },
        RUN_DIR / f"{run_name}.pth"
    )

    return metrics


# ----------------------------------------
# RUN ALL EXPERIMENTS
# ----------------------------------------

results = []

for seed in SEEDS:

    for model_name in [
        "Classical DNN",
        "Hybrid QNN"
    ]:

        print(
            f"\nStarting {model_name}, seed={seed}"
        )

        result = run_model(
            model_name,
            seed
        )

        results.append(result)

        # Save after every run
        pd.DataFrame(results).to_csv(
            OUT_DIR / "repeated_runs.csv",
            index=False
        )


with open(
    OUT_DIR / "experiment_config.json",
    "w"
) as file:

    json.dump(
        {
            "seeds": SEEDS,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "training_samples": len(y_train),
            "validation_samples": len(y_val),
            "checkpoint_rule": "minimum validation loss",
            "dataset": "WDBC",
            "test_set_used": False
        },
        file,
        indent=4
    )

print("\nRepeated experiments completed.")
print("Results:", OUT_DIR / "repeated_runs.csv")
