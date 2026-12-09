
import argparse
import hashlib
import json
import platform
import random
import sys
import time

from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    TensorDataset
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    brier_score_loss,
    confusion_matrix
)


# ========================================
# 1. PROJECT CONFIGURATION
# ========================================

ROOT = Path(__file__).resolve().parents[3]

CLASSICAL_SOURCE = (
    ROOT / "backend" / "ml"
    / "cardiovascular"
)

QUANTUM_SOURCE = (
    ROOT / "backend" / "quantum_ml"
    / "cardiovascular"
)

# Support existing scripts that use local imports.
sys.path.insert(0, str(CLASSICAL_SOURCE))
sys.path.insert(0, str(QUANTUM_SOURCE))

from classical_dnn import CardiovascularDNN

from hybrid_model import (
    CardiovascularHybridClassifier
)


DATA_DIR = (
    ROOT / "datasets" / "processed"
    / "cardiovascular" / "classical"
)

TRAIN_PATH = DATA_DIR / "cardio_train.csv"
VAL_PATH = DATA_DIR / "cardio_validation.csv"

SEEDS = [11, 22, 33, 44, 55]

EPOCHS = 50
BATCH_SIZE = 128
LEARNING_RATE = 0.001
PATIENCE = 10
THRESHOLD = 0.5
CPU_THREADS = 2

TARGET = "cardio"

DEVICE = torch.device("cpu")


# ========================================
# 2. UTILITY FUNCTIONS
# ========================================

def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def save_json(data, path):

    path = Path(path)

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )

    temporary.replace(path)


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ========================================
# 3. LOAD AND VALIDATE DATA
# ========================================

def load_data(smoke=False):

    train_df = pd.read_csv(TRAIN_PATH)

    val_df = pd.read_csv(VAL_PATH)

    feature_columns = [
        column
        for column in train_df.columns
        if column != TARGET
    ]

    validation_columns = [
        column
        for column in val_df.columns
        if column != TARGET
    ]

    if feature_columns != validation_columns:

        raise ValueError(
            "Feature order mismatch"
        )

    if len(feature_columns) != 16:

        raise ValueError(
            "Expected 16 classical features"
        )

    if smoke:

        train_df = train_df.head(512)

        val_df = val_df.head(256)

    for df in [train_df, val_df]:

        if set(df[TARGET].unique()) != {0, 1}:

            raise ValueError(
                "Both target classes are required"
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
            "Non-finite features detected"
        )

    return (
        X_train,
        y_train,
        X_val,
        y_val,
        feature_columns
    )


# ========================================
# 4. BUILD CONTROLLED MODEL PAIRS
# ========================================

def create_model(model_name, seed):

    set_seed(seed)

    classical = CardiovascularDNN(
        input_features=16
    )

    if model_name == "dnn":

        return classical.to(DEVICE)

    if model_name == "hybrid":

        set_seed(seed + 10000)

        hybrid = CardiovascularHybridClassifier(

            input_features=16,

            num_qubits=4,

            num_layers=2
        )

        # Match the initial shared classical weights.
        hybrid.feature_extractor.load_state_dict(
            classical.feature_extractor.state_dict()
        )

        hybrid.classifier.load_state_dict(
            classical.classifier.state_dict()
        )

        return hybrid.to(DEVICE)

    raise ValueError(
        f"Unknown model: {model_name}"
    )


# ========================================
# 5. CREATE DATA LOADERS
# ========================================

def create_loaders(
    X_train,
    y_train,
    X_val,
    y_val,
    seed
):

    generator = torch.Generator()

    generator.manual_seed(seed)

    train_dataset = TensorDataset(

        torch.from_numpy(X_train),

        torch.from_numpy(y_train)
    )

    val_dataset = TensorDataset(

        torch.from_numpy(X_val),

        torch.from_numpy(y_val)
    )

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

    return train_loader, val_loader


# ========================================
# 6. TRAIN ONE EPOCH
# ========================================

def train_epoch(
    model,
    loader,
    optimizer,
    criterion
):

    model.train()

    total_loss = 0.0

    total = 0

    for features, labels in loader:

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

        total_loss += (
            loss.item() * len(labels)
        )

        total += len(labels)

    return total_loss / total


# ========================================
# 7. VALIDATION FUNCTION
# ========================================

def evaluate(
    model,
    loader,
    criterion
):

    model.eval()

    total_loss = 0.0

    total = 0

    probabilities = []

    actual = []

    with torch.no_grad():

        for features, labels in loader:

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

            scores = torch.sigmoid(logits)

            probabilities.append(
                scores.cpu().numpy()
            )

            actual.append(
                labels.cpu().numpy()
            )

            total_loss += (
                loss.item() * len(labels)
            )

            total += len(labels)

    return (

        total_loss / total,

        np.concatenate(probabilities),

        np.concatenate(actual).astype(int)
    )


# ========================================
# 8. CALCULATE METRICS
# ========================================

def calculate_metrics(
    actual,
    probabilities
):

    predicted = (
        probabilities >= THRESHOLD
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
        ),

        "f1_score": float(
            f1_score(
                actual,
                predicted,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                actual,
                probabilities
            )
        ),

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

        "true_negative": int(tn),

        "false_positive": int(fp),

        "false_negative": int(fn),

        "true_positive": int(tp)
    }


# ========================================
# 9. RUN ONE EXPERIMENT
# ========================================

def run_experiment(
    model_name,
    seed,
    data,
    config,
    runs_dir
):

    (
        X_train,
        y_train,
        X_val,
        y_val,
        feature_columns
    ) = data

    run_name = f"{model_name}_seed_{seed}"

    checkpoint_path = (
        runs_dir / f"{run_name}.pth"
    )

    metrics_path = (
        runs_dir / f"{run_name}_metrics.json"
    )

    history_path = (
        runs_dir / f"{run_name}_history.csv"
    )

    predictions_path = (
        runs_dir / f"{run_name}_predictions.csv"
    )

    # Resume completed runs.
    if all(
        path.exists()
        for path in [
            metrics_path,
            checkpoint_path,
            history_path,
            predictions_path
        ]
    ):

        with metrics_path.open(
            encoding="utf-8"
        ) as file:

            previous = json.load(file)

        if (
            previous["checkpoint_sha256"]
            == sha256(checkpoint_path)
            and previous["history_sha256"]
            == sha256(history_path)
            and previous["predictions_sha256"]
            == sha256(predictions_path)
        ):

            print(
                f"Skipping completed run: {run_name}"
            )

            return previous

    print("\n" + "=" * 55)

    print(
        f"MODEL: {model_name} | SEED: {seed}"
    )

    print("=" * 55)

    model = create_model(
        model_name,
        seed
    )

    train_loader, val_loader = create_loaders(

        X_train,
        y_train,
        X_val,
        y_val,
        seed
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

    quantum_parameters = 0

    if model_name == "hybrid":

        quantum_parameters = sum(

            p.numel()

            for p in model.quantum_layer.parameters()

            if p.requires_grad
        )

    expected = (
        513 if model_name == "dnn"
        else 517
    )

    if parameter_count != expected:

        raise ValueError(
            "Unexpected model parameter count"
        )

    best_loss = float("inf")

    best_epoch = 0

    no_improvement = 0

    history = []

    start = time.perf_counter()

    for epoch in range(
        1,
        config["epochs"] + 1
    ):

        epoch_start = time.perf_counter()

        train_loss = train_epoch(

            model,
            train_loader,
            optimizer,
            criterion
        )

        val_loss, scores, actual = evaluate(

            model,
            val_loader,
            criterion
        )

        val_auc = float(
            roc_auc_score(actual, scores)
        )

        history.append({

            "epoch": epoch,

            "train_loss": train_loss,

            "validation_loss": val_loss,

            "validation_roc_auc": val_auc,

            "epoch_time_seconds": (
                time.perf_counter()
                - epoch_start
            )
        })

        print(

            f"Epoch {epoch}/{config['epochs']} | "

            f"Train Loss: {train_loss:.4f} | "

            f"Val Loss: {val_loss:.4f} | "

            f"Val AUC: {val_auc:.4f}",

            flush=True
        )

        if val_loss < best_loss:

            best_loss = val_loss

            best_epoch = epoch

            no_improvement = 0

            torch.save({

                "model_name": model_name,

                "model_state_dict": (
                    model.state_dict()
                ),

                "seed": seed,

                "input_features": 16,

                "num_qubits": (
                    4 if model_name == "hybrid"
                    else 0
                ),

                "num_layers": (
                    2 if model_name == "hybrid"
                    else 0
                ),

                "feature_columns": feature_columns,

                "best_epoch": best_epoch,

                "validation_loss": best_loss,

                "classification_threshold": THRESHOLD,

                "parameter_count": parameter_count,

                "quantum_parameters": quantum_parameters,

                "train_sha256": config["train_sha256"],

                "validation_sha256": config[
                    "validation_sha256"
                ],

                "research_only": True

            }, checkpoint_path)

        else:

            no_improvement += 1

        if no_improvement >= PATIENCE:

            print(
                f"Early stopping at epoch {epoch}"
            )

            break

    training_time = (
        time.perf_counter() - start
    )

    # Reload the best validation checkpoint.
    checkpoint = torch.load(

        checkpoint_path,

        map_location="cpu",

        weights_only=True
    )

    model.load_state_dict(

        checkpoint["model_state_dict"]
    )

    start = time.perf_counter()

    val_loss, probabilities, actual = evaluate(

        model,
        val_loader,
        criterion
    )

    evaluation_time = (
        time.perf_counter() - start
    )

    # Separate forward-pass timing on the same
    # validation data, with a warm-up.
    model.eval()

    X_tensor = torch.from_numpy(X_val)

    with torch.no_grad():

        _ = model(X_tensor[:BATCH_SIZE])

        latency_runs = []

        for _ in range(3):

            start = time.perf_counter()

            for batch in X_tensor.split(BATCH_SIZE):

                _ = torch.sigmoid(
                    model(batch)
                )

            latency_runs.append(
                time.perf_counter() - start
            )

    inference_time = float(
        np.median(latency_runs)
    )

    metrics = calculate_metrics(
        actual,
        probabilities
    )

    metrics.update({

        "model": model_name,

        "seed": seed,

        "best_epoch": best_epoch,

        "epochs_completed": len(history),

        "validation_loss": val_loss,

        "parameter_count": parameter_count,

        "quantum_parameters": quantum_parameters,

        "training_time_seconds": training_time,

        "validation_evaluation_seconds": evaluation_time,

        "inference_time_seconds": inference_time,

        "inference_ms_per_sample": (
            inference_time * 1000 / len(actual)
        ),

        "train_samples": len(X_train),

        "validation_samples": len(X_val),

        "feature_count": len(feature_columns),

        "threshold": THRESHOLD,

        "device": str(DEVICE),

        "test_set_used": False
    })

    pd.DataFrame(history).to_csv(

        history_path,

        index=False
    )

    pd.DataFrame({

        "sample_index": np.arange(len(actual)),

        "actual": actual,

        "predicted": (
            probabilities >= THRESHOLD
        ).astype(int),

        "positive_probability": probabilities

    }).to_csv(

        predictions_path,

        index=False
    )

    metrics.update({

        "checkpoint_sha256": sha256(checkpoint_path),

        "history_sha256": sha256(history_path),

        "predictions_sha256": sha256(predictions_path)
    })

    # The metrics file acts as the completion marker.
    save_json(metrics, metrics_path)

    print(
        f"Completed {run_name}: "
        f"AUC={metrics['roc_auc']:.4f}"
    )

    return metrics


# ========================================
# 10. MAIN BENCHMARK PIPELINE
# ========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--smoke",

        action="store_true",

        help="Run a small functionality test"
    )

    args = parser.parse_args()

    torch.set_num_threads(CPU_THREADS)

    torch.set_num_interop_threads(1)

    torch.use_deterministic_algorithms(True)

    output_dir = (

        ROOT / "research" / "results"

        / "cardiovascular"

        / (
            "benchmarking_smoke"
            if args.smoke
            else "benchmarking"
        )
    )

    runs_dir = output_dir / "runs"

    runs_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    data = load_data(
        smoke=args.smoke
    )

    seeds = [11] if args.smoke else SEEDS

    config = {

        "mode": (
            "smoke" if args.smoke
            else "full"
        ),

        "seeds": seeds,

        "epochs": (
            1 if args.smoke
            else EPOCHS
        ),

        "batch_size": BATCH_SIZE,

        "learning_rate": LEARNING_RATE,

        "patience": PATIENCE,

        "threshold": THRESHOLD,

        "device": "cpu",

        "cpu_threads": CPU_THREADS,

        "train_samples": len(data[0]),

        "validation_samples": len(data[2]),

        "feature_columns": data[4],

        "train_sha256": sha256(TRAIN_PATH),

        "validation_sha256": sha256(VAL_PATH),

        "source_hashes": {

            "dnn": sha256(
                CLASSICAL_SOURCE / "classical_dnn.py"
            ),

            "hybrid": sha256(
                QUANTUM_SOURCE / "hybrid_model.py"
            ),

            "qnn": sha256(
                QUANTUM_SOURCE / "qnn_model.py"
            ),

            "benchmark_script": sha256(__file__)
        },

        "shared_classical_initialisation": True,

        "matched_batch_order": True,

        "deterministic_algorithms": True,

        "python_version": platform.python_version(),

        "platform": platform.platform(),

        "processor": platform.processor(),

        "versions": {

            name: version(name)

            for name in [

                "torch",

                "pennylane",

                "numpy",

                "pandas",

                "scikit-learn",

                "scipy"
            ]
        },

        "test_set_used": False
    }

    config_path = (
        output_dir / "experiment_config.json"
    )

    # Prevent mixing runs from different experiments.
    if config_path.exists():

        with config_path.open(
            encoding="utf-8"
        ) as file:

            existing_config = json.load(file)

        if existing_config != config:

            raise RuntimeError(

                "Experiment configuration changed. "

                "Archive the old results directory "

                "before starting a new experiment."
            )

    else:

        save_json(
            config,
            config_path
        )

    all_results = []

    total_runs = len(seeds) * 2

    print("Total training runs:", total_runs)

    print("Device:", DEVICE)

    print("Training samples:", len(data[0]))

    print("Validation samples:", len(data[2]))

    for index, seed in enumerate(seeds):

        # Alternate training order to reduce
        # systematic ordering effects.
        model_order = (

            ["dnn", "hybrid"]

            if index % 2 == 0

            else ["hybrid", "dnn"]
        )

        for model_name in model_order:

            if (
                sha256(TRAIN_PATH)
                != config["train_sha256"]

                or sha256(VAL_PATH)
                != config["validation_sha256"]
            ):

                raise RuntimeError(
                    "Dataset files have changed"
                )

            result = run_experiment(

                model_name,

                seed,

                data,

                config,

                runs_dir
            )

            all_results.append(result)

            pd.DataFrame(all_results).to_csv(

                output_dir / "repeated_runs.csv",

                index=False
            )

            print(

                f"Benchmark progress: "

                f"{len(all_results)}/{total_runs}"
            )

    print("\nAll benchmarking runs completed.")

    print("Results:", output_dir)


if __name__ == "__main__":

    main()
