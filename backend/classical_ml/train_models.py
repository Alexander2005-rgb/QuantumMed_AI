
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    confusion_matrix
)

from xgboost import XGBClassifier


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "datasets" / "processed" / "classical"

MODEL_DIR = ROOT / "artifacts" / "classical_models"

RESULT_DIR = ROOT / "research" / "results" / "classical"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD PREPROCESSED DATA
# ==========================================

def load_data():

    print("\nLoading preprocessed datasets...")

    train = pd.read_csv(DATA_DIR / "wdbc_train.csv")
    val = pd.read_csv(DATA_DIR / "wdbc_validation.csv")

    X_train = train.drop(columns=["diagnosis"])
    y_train = train["diagnosis"]

    X_val = val.drop(columns=["diagnosis"])
    y_val = val["diagnosis"]

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    return X_train, y_train, X_val, y_val


# ==========================================
# 3. DEFINE CLASSICAL MODELS
# ==========================================

def create_models():

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=42
        ),

        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        )
    }

    return models


# ==========================================
# 4. CALCULATE EVALUATION METRICS
# ==========================================

def calculate_metrics(model, X, y):

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0

    metrics = {

        "accuracy": accuracy_score(y, predictions),

        "precision": precision_score(
            y, predictions, zero_division=0
        ),

        "recall_sensitivity": recall_score(
            y, predictions, zero_division=0
        ),

        "specificity": specificity,

        "f1_score": f1_score(
            y, predictions, zero_division=0
        ),

        "roc_auc": roc_auc_score(y, probabilities),

        "pr_auc": average_precision_score(
            y, probabilities
        ),

        "mcc": matthews_corrcoef(y, predictions),

        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    }

    return metrics


# ==========================================
# 5. TRAIN AND EVALUATE MODELS
# ==========================================

def train_all_models():

    X_train, y_train, X_val, y_val = load_data()

    models = create_models()

    results = []

    print("\n================================")
    print("CLASSICAL ML TRAINING STARTED")
    print("================================")

    for name, model in models.items():

        print(f"\nTraining: {name}")

        # Train using training data only
        model.fit(X_train, y_train)

        # Evaluate using validation data
        metrics = calculate_metrics(
            model,
            X_val,
            y_val
        )

        print("\nValidation results:")

        for metric, value in metrics.items():

            if isinstance(value, float):
                print(f"{metric}: {value:.4f}")
            else:
                print(f"{metric}: {value}")

        # Save trained model
        filename = name.lower().replace(" ", "_") + ".joblib"

        joblib.dump(
            model,
            MODEL_DIR / filename
        )

        print("Model saved:", filename)

        results.append({
            "model": name,
            **metrics
        })

    # ======================================
    # SAVE COMPARISON RESULTS
    # ======================================

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULT_DIR / "validation_comparison.csv",
        index=False
    )

    # Save JSON results too
    with open(
        RESULT_DIR / "validation_comparison.json",
        "w"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    # ======================================
    # VISUALISE MODEL COMPARISON
    # ======================================

    metrics_to_plot = [
        "accuracy",
        "precision",
        "recall_sensitivity",
        "specificity",
        "f1_score",
        "roc_auc"
    ]

    plot_df = results_df.set_index("model")[
        metrics_to_plot
    ]

    ax = plot_df.plot(
        kind="bar",
        figsize=(12, 6),
        ylim=(0, 1.05)
    )

    ax.set_title(
        "Classical ML Model Comparison - Validation"
    )

    ax.set_ylabel("Score")
    ax.set_xlabel("Machine Learning Models")

    plt.xticks(rotation=15)
    plt.legend(loc="lower right")
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "model_comparison.png",
        dpi=300
    )

    plt.show()

    print("\n================================")
    print("CLASSICAL ML TRAINING COMPLETED")
    print("================================")

    print("\nModel comparison:")
    print(
        results_df[
            ["model", "accuracy", "recall_sensitivity",
             "specificity", "f1_score", "roc_auc"]
        ].to_string(index=False)
    )

    print("\nResults saved successfully!")


if __name__ == "__main__":
    train_all_models()
