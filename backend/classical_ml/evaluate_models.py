
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef
)


# ==========================================
# PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "datasets" / "processed" / "classical"
MODEL_DIR = ROOT / "artifacts" / "classical_models"

RESULT_DIR = ROOT / "research" / "results" / "classical"

CM_DIR = RESULT_DIR / "confusion_matrices"
ROC_DIR = RESULT_DIR / "roc_curves"
PR_DIR = RESULT_DIR / "precision_recall"

for directory in [CM_DIR, ROC_DIR, PR_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD VALIDATION DATA
# ==========================================

def load_validation_data():

    df = pd.read_csv(DATA_DIR / "wdbc_validation.csv")

    X = df.drop(columns=["diagnosis"])
    y = df["diagnosis"]

    return X, y


# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "SVM": "svm.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib"
}


# ==========================================
# EVALUATE EACH MODEL
# ==========================================

def evaluate_model(name, model, X, y):

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)[:, 1]

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "sensitivity": recall_score(
            y, predictions, zero_division=0
        ),
        "specificity": specificity,
        "f1_score": f1_score(
            y, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y, probabilities),
        "pr_auc": average_precision_score(y, probabilities),
        "mcc": matthews_corrcoef(y, predictions),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

    # Classification report
    report = classification_report(
        y,
        predictions,
        target_names=["Benign", "Malignant"],
        zero_division=0
    )

    report_file = RESULT_DIR / (
        name.lower().replace(" ", "_") +
        "_classification_report.txt"
    )

    report_file.write_text(report, encoding="utf-8")

    print(f"\n{name}")
    print(report)

    # Confusion matrix
    cm = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Benign", "Malignant"]
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        CM_DIR / (
            name.lower().replace(" ", "_") + ".png"
        ),
        dpi=300
    )

    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(y, probabilities)

    roc_value = auc(fpr, tpr)

    plt.figure(figsize=(7, 5))

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {roc_value:.3f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{name} - ROC Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        ROC_DIR / (
            name.lower().replace(" ", "_") + ".png"
        ),
        dpi=300
    )

    plt.close()

    # Precision-Recall curve
    precision, recall, _ = precision_recall_curve(
        y,
        probabilities
    )

    ap = average_precision_score(y, probabilities)

    plt.figure(figsize=(7, 5))

    plt.plot(
        recall,
        precision,
        label=f"{name} (AP = {ap:.3f})"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{name} - Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        PR_DIR / (
            name.lower().replace(" ", "_") + ".png"
        ),
        dpi=300
    )

    plt.close()

    return metrics


# ==========================================
# MAIN
# ==========================================

def main():

    X, y = load_validation_data()

    all_results = []

    for name, filename in MODEL_FILES.items():

        model_path = MODEL_DIR / filename

        if not model_path.exists():
            print(f"Skipping {name}: model file not found.")
            continue

        print("\nEvaluating:", name)

        model = joblib.load(model_path)

        metrics = evaluate_model(
            name,
            model,
            X,
            y
        )

        all_results.append(metrics)

    results_df = pd.DataFrame(all_results)

    output_file = RESULT_DIR / "advanced_validation_results.csv"

    results_df.to_csv(output_file, index=False)

    print("\n================================")
    print("ADVANCED EVALUATION COMPLETED")
    print("================================")

    print(results_df.to_string(index=False))

    print("\nSaved results:", output_file)


if __name__ == "__main__":
    main()
