
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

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

warnings.filterwarnings(
    "ignore",
    category=FutureWarning
)

# ========================================
# CONFIGURATION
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
    / "cardiovascular" / "classical"
)

PRED_DIR = RESULT_DIR / "predictions"
METRIC_DIR = RESULT_DIR / "metrics"
FIGURE_DIR = RESULT_DIR / "figures"

for directory in [
    MODEL_DIR,
    PRED_DIR,
    METRIC_DIR,
    FIGURE_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

SEED = 42
TARGET = "cardio"
THRESHOLD = 0.5


# ========================================
# 1. LOAD DATA
# ========================================

train_df = pd.read_csv(
    DATA_DIR / "cardio_train.csv"
)

val_df = pd.read_csv(
    DATA_DIR / "cardio_validation.csv"
)

if TARGET not in train_df.columns:
    raise ValueError("Training target missing")

if TARGET not in val_df.columns:
    raise ValueError("Validation target missing")

feature_columns = [
    col for col in train_df.columns
    if col != TARGET
]

validation_columns = [
    col for col in val_df.columns
    if col != TARGET
]

if feature_columns != validation_columns:
    raise ValueError(
        "Training and validation features differ"
    )

if len(feature_columns) != 16:
    raise ValueError(
        "Expected 16 preprocessed features"
    )

X_train = train_df[
    feature_columns
].to_numpy(dtype=np.float32)

y_train = train_df[
    TARGET
].to_numpy(dtype=int)

X_val = val_df[
    feature_columns
].to_numpy(dtype=np.float32)

y_val = val_df[
    TARGET
].to_numpy(dtype=int)

if not (
    np.isfinite(X_train).all()
    and np.isfinite(X_val).all()
):
    raise ValueError(
        "Input data contains non-finite values"
    )

if not (
    set(np.unique(y_train)) == {0, 1}
    and set(np.unique(y_val)) == {0, 1}
):
    raise ValueError(
        "Both datasets must contain classes 0 and 1"
    )

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Input features:", len(feature_columns))


# ========================================
# 2. MODEL DEFINITIONS
# ========================================

models = {
    "logistic_regression": LogisticRegression(
        max_iter=2000,
        C=1.0,
        random_state=SEED
    ),

    "random_forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=3,
        random_state=SEED,
        n_jobs=-1
    ),

    "svm": SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=True,
        random_state=SEED,
        cache_size=500
    ),

    "xgboost": XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1
    )
}


# ========================================
# 3. EVALUATION FUNCTION
# ========================================

def evaluate_model(
    model,
    X,
    y
):

    probabilities = model.predict_proba(X)[:, 1]

    predicted = (
        probabilities >= THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predicted,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "accuracy": float(
            accuracy_score(y, predicted)
        ),
        "precision": float(
            precision_score(
                y, predicted,
                zero_division=0
            )
        ),
        "sensitivity": float(
            recall_score(
                y, predicted,
                zero_division=0
            )
        ),
        "specificity": float(
            tn / (tn + fp)
            if tn + fp else 0
        ),
        "f1_score": float(
            f1_score(
                y, predicted,
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y, probabilities
            )
        ),
        "average_precision": float(
            average_precision_score(
                y, probabilities
            )
        ),
        "mcc": float(
            matthews_corrcoef(
                y, predicted
            )
        ),
        "brier_score": float(
            brier_score_loss(
                y, probabilities
            )
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    }

    return metrics, predicted, probabilities


# ========================================
# 4. SAVE MODEL FIGURES
# ========================================

def save_figures(
    model_name,
    actual,
    predicted,
    probabilities
):

    # Confusion matrix
    cm = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Negative", "Positive"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(
        f"{model_name} - Validation Confusion Matrix"
    )

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / f"{model_name}_confusion.png",
        dpi=300
    )
    plt.close(fig)

    # ROC curve
    fpr, tpr, _ = roc_curve(
        actual,
        probabilities
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        fpr,
        tpr,
        label=(
            f"AUC = "
            f"{roc_auc_score(actual, probabilities):.4f}"
        )
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{model_name} - ROC Curve")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / f"{model_name}_roc.png",
        dpi=300
    )
    plt.close(fig)

    # Precision-recall curve
    precision, recall, _ = (
        precision_recall_curve(
            actual,
            probabilities
        )
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(
        recall,
        precision,
        label=(
            "AP = "
            f"{average_precision_score(actual, probabilities):.4f}"
        )
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(
        f"{model_name} - Precision Recall Curve"
    )
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / f"{model_name}_pr.png",
        dpi=300
    )
    plt.close(fig)


# ========================================
# 5. TRAIN ALL MODELS
# ========================================

all_results = []

for model_name, model in models.items():

    print("\n" + "=" * 55)
    print("Training:", model_name)
    print("=" * 55)

    start_time = time.perf_counter()

    model.fit(
        X_train,
        y_train
    )

    training_time = (
        time.perf_counter() - start_time
    )

    metrics, predicted, probabilities = (
        evaluate_model(
            model,
            X_val,
            y_val
        )
    )

    metrics.update({
        "model": model_name,
        "training_time_seconds": float(
            training_time
        ),
        "train_samples": int(
            len(y_train)
        ),
        "validation_samples": int(
            len(y_val)
        ),
        "feature_count": len(
            feature_columns
        ),
        "threshold": THRESHOLD
    })

    # Save trained model
    model_path = (
        MODEL_DIR / f"{model_name}.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    # Save validation predictions
    prediction_df = pd.DataFrame({
        "sample_index": np.arange(
            len(y_val)
        ),
        "actual": y_val,
        "predicted": predicted,
        "positive_probability": probabilities
    })

    prediction_df.to_csv(
        PRED_DIR / f"{model_name}_predictions.csv",
        index=False
    )

    # Save individual metrics
    with open(
        METRIC_DIR / f"{model_name}_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metrics,
            file,
            indent=4
        )

    save_figures(
        model_name,
        y_val,
        predicted,
        probabilities
    )

    all_results.append(metrics)

    # Save progressively
    pd.DataFrame(all_results).to_csv(
        RESULT_DIR / "classical_model_results.csv",
        index=False
    )

    print(
        f"Accuracy: {metrics['accuracy']:.4f}"
    )
    print(
        f"Sensitivity: {metrics['sensitivity']:.4f}"
    )
    print(
        f"Specificity: {metrics['specificity']:.4f}"
    )
    print(
        f"ROC-AUC: {metrics['roc_auc']:.4f}"
    )
    print(
        f"F1-score: {metrics['f1_score']:.4f}"
    )
    print(
        f"Training time: {training_time:.2f}s"
    )


# ========================================
# 6. SAVE FEATURE METADATA
# ========================================

with open(
    MODEL_DIR / "model_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        {
            "dataset": "Cardiovascular Disease Dataset",
            "target": TARGET,
            "target_definition": (
                "Recorded cardiovascular disease "
                "status in the source dataset"
            ),
            "feature_columns": feature_columns,
            "classification_threshold": THRESHOLD,
            "random_seed": SEED,
            "preprocessor": (
                "artifacts/cardiovascular/"
                "preprocessors/cardio_preprocessor.joblib"
            ),
            "selection_split": "validation",
            "test_set_used": False,
            "research_only": True
        },
        file,
        indent=4
    )

print("\nAll classical models trained successfully.")
print("Models saved to:", MODEL_DIR)
print("Results saved to:", RESULT_DIR)
