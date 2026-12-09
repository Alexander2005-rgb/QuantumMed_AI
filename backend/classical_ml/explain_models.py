
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC


# ==========================================
# PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "datasets" / "processed" / "classical"

MODEL_DIR = ROOT / "artifacts" / "classical_models"

OUTPUT_DIR = (
    ROOT / "research" / "results" / "classical" / "shap"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD DATA
# ==========================================

train_df = pd.read_csv(DATA_DIR / "wdbc_train.csv")

val_df = pd.read_csv(DATA_DIR / "wdbc_validation.csv")

X_train = train_df.drop(columns=["diagnosis"])
X_val = val_df.drop(columns=["diagnosis"])

feature_names = X_train.columns.tolist()

# Small background sample for SHAP
background = X_train.sample(
    n=min(30, len(X_train)),
    random_state=42
)

# Explain a manageable validation sample
X_explain = X_val.iloc[
    :min(50, len(X_val))
].copy()


# ==========================================
# LOAD MODELS
# ==========================================

model_files = {
    "Logistic Regression": "logistic_regression.joblib",
    "SVM": "svm.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib"
}


# ==========================================
# NORMALISE SHAP OUTPUT
# ==========================================

def get_positive_class_values(values):

    # Older SHAP versions may return a list:
    # one array for each class.

    if isinstance(values, list):
        return np.asarray(values[1])

    values = np.asarray(values)

    # Some newer versions return:
    # samples x features x classes

    if values.ndim == 3:
        return values[:, :, 1]

    return values


# ==========================================
# CREATE SHAP EXPLAINER
# ==========================================

def create_explanation(name, model):

    print(f"\nGenerating SHAP for {name}...")

    if name == "Logistic Regression":

        explainer = shap.LinearExplainer(
            model,
            background
        )

        values = explainer.shap_values(X_explain)

    elif name in ["Random Forest", "XGBoost"]:

        explainer = shap.TreeExplainer(model)

        values = explainer.shap_values(X_explain)

    elif name == "SVM":

        # KernelExplainer uses a small background
        # because model evaluations can be expensive.

        background_array = background.to_numpy()

        explain_array = X_explain.to_numpy()

        predict_function = lambda data: model.predict_proba(
            pd.DataFrame(
                data,
                columns=feature_names
            )
        )[:, 1]

        explainer = shap.KernelExplainer(
            predict_function,
            background_array
        )

        values = explainer.shap_values(
            explain_array,
            nsamples=100
        )

    else:
        raise ValueError("Unsupported model.")

    values = get_positive_class_values(values)

    if values.ndim != 2:
        raise ValueError(
            f"Unexpected SHAP output shape: {values.shape}"
        )

    return values


# ==========================================
# GENERATE PLOTS
# ==========================================

def save_shap_results(name, values):

    safe_name = name.lower().replace(" ", "_")

    # Save numerical SHAP values
    shap_df = pd.DataFrame(
        values,
        columns=feature_names
    )

    shap_df.to_csv(
        OUTPUT_DIR / f"{safe_name}_shap_values.csv",
        index=False
    )

    # Summary beeswarm plot
    shap.summary_plot(
        values,
        X_explain,
        show=False,
        max_display=15
    )

    plt.title(f"{name} - SHAP Summary")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{safe_name}_summary.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Mean absolute SHAP importance
    importance = np.abs(values).mean(axis=0)

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap": importance
    }).sort_values(
        "mean_absolute_shap",
        ascending=False
    )

    importance_df.to_csv(
        OUTPUT_DIR / f"{safe_name}_importance.csv",
        index=False
    )

    # Feature importance bar plot
    top_features = importance_df.head(15).sort_values(
        "mean_absolute_shap"
    )

    plt.figure(figsize=(9, 6))

    plt.barh(
        top_features["feature"],
        top_features["mean_absolute_shap"]
    )

    plt.xlabel("Mean Absolute SHAP Value")
    plt.title(f"{name} - Feature Importance")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{safe_name}_importance.png",
        dpi=300
    )

    plt.close()

    # Individual explanation for first validation sample
    prediction = X_explain.iloc[[0]]

    if name == "Logistic Regression":
        single_explainer = shap.LinearExplainer(
            joblib.load(MODEL_DIR / model_files[name]),
            background
        )
        single_values = single_explainer.shap_values(
            prediction
        )

    elif name in ["Random Forest", "XGBoost"]:
        single_explainer = shap.TreeExplainer(
            joblib.load(MODEL_DIR / model_files[name])
        )
        single_values = single_explainer.shap_values(
            prediction
        )

    else:
        single_values = values[0:1]

    single_values = get_positive_class_values(
        single_values
    )

    if single_values.ndim == 1:
        single_values = single_values.reshape(1, -1)

    if single_values.shape[1] != len(feature_names):
        raise ValueError("Unexpected individual SHAP shape.")

    # Waterfall plot for non-SVM models
    if name != "SVM":

        base_value = np.asarray(
            single_explainer.expected_value
        )

        if base_value.ndim > 0:
            base_value = base_value.reshape(-1)[-1]

        explanation = shap.Explanation(
            values=single_values[0],
            base_values=float(base_value),
            data=prediction.iloc[0].to_numpy(),
            feature_names=feature_names
        )

        shap.plots.waterfall(
            explanation,
            max_display=12,
            show=False
        )

        plt.savefig(
            OUTPUT_DIR / f"{safe_name}_waterfall.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    print("SHAP results saved for:", name)


# ==========================================
# MAIN
# ==========================================

def main():

    print("Starting SHAP explainability...")

    for name, filename in model_files.items():

        path = MODEL_DIR / filename

        if not path.exists():
            print("Model not found:", name)
            continue

        model = joblib.load(path)

        values = create_explanation(name, model)

        save_shap_results(name, values)

    print("\n================================")
    print("SHAP EXPLAINABILITY COMPLETED")
    print("================================")

    print("Results saved at:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
