
import argparse
import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split


# ============================================
# 1. PROJECT CONFIGURATION
# ============================================

ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    ROOT / "datasets" / "raw"
    / "alzheimers"
    / "alzheimers_disease_data.csv"
)

METADATA_DIR = (
    ROOT / "datasets" / "metadata"
)

RESULT_DIR = (
    ROOT / "research" / "results"
    / "alzheimers" / "eda"
)

FIGURE_DIR = RESULT_DIR / "figures"

SPLIT_PATH = (
    METADATA_DIR
    / "alzheimers_split_indices.json"
)

for directory in [
    METADATA_DIR,
    RESULT_DIR,
    FIGURE_DIR
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )

SEED = 42
TARGET = "Diagnosis"

DATASET_URL = (
    "https://www.kaggle.com/datasets/"
    "rabieelkharoua/alzheimers-disease-dataset"
)

sns.set_theme(style="whitegrid")


# ============================================
# 2. FEATURE CONFIGURATION
# ============================================

ADMIN_COLUMNS = [
    "PatientID",
    "DoctorInCharge"
]

DEMOGRAPHIC_FEATURES = [
    "Age",
    "Gender",
    "Ethnicity",
    "EducationLevel"
]

LIFESTYLE_FEATURES = [
    "BMI",
    "Smoking",
    "AlcoholConsumption",
    "PhysicalActivity",
    "DietQuality",
    "SleepQuality"
]

MEDICAL_FEATURES = [
    "FamilyHistoryAlzheimers",
    "CardiovascularDisease",
    "Diabetes",
    "Depression",
    "HeadInjury",
    "Hypertension"
]

CLINICAL_FEATURES = [
    "SystolicBP",
    "DiastolicBP",
    "CholesterolTotal",
    "CholesterolLDL",
    "CholesterolHDL",
    "CholesterolTriglycerides"
]

COGNITIVE_FEATURES = [
    "MMSE",
    "FunctionalAssessment",
    "MemoryComplaints",
    "BehavioralProblems",
    "ADL"
]

SYMPTOM_FEATURES = [
    "Confusion",
    "Disorientation",
    "PersonalityChanges",
    "DifficultyCompletingTasks",
    "Forgetfulness"
]

REDUCED_FEATURES = (
    DEMOGRAPHIC_FEATURES
    + LIFESTYLE_FEATURES
    + MEDICAL_FEATURES
    + CLINICAL_FEATURES
)

FULL_FEATURES = (
    REDUCED_FEATURES
    + COGNITIVE_FEATURES
    + SYMPTOM_FEATURES
)

EXPECTED_COLUMNS = (
    ADMIN_COLUMNS
    + FULL_FEATURES
    + [TARGET]
)

NUMERIC_RANGES = {
    "Age": (60, 90),
    "BMI": (15, 40),
    "AlcoholConsumption": (0, 20),
    "PhysicalActivity": (0, 10),
    "DietQuality": (0, 10),
    "SleepQuality": (4, 10),
    "SystolicBP": (90, 180),
    "DiastolicBP": (60, 120),
    "CholesterolTotal": (150, 300),
    "CholesterolLDL": (50, 200),
    "CholesterolHDL": (20, 100),
    "CholesterolTriglycerides": (50, 400),
    "MMSE": (0, 30),
    "FunctionalAssessment": (0, 10),
    "ADL": (0, 10)
}

BINARY_FEATURES = [
    "Gender",
    "Smoking",
    "FamilyHistoryAlzheimers",
    "CardiovascularDisease",
    "Diabetes",
    "Depression",
    "HeadInjury",
    "Hypertension",
    "MemoryComplaints",
    "BehavioralProblems",
    "Confusion",
    "Disorientation",
    "PersonalityChanges",
    "DifficultyCompletingTasks",
    "Forgetfulness"
]

CATEGORY_CODES = {
    feature: [0, 1]
    for feature in BINARY_FEATURES
}

CATEGORY_CODES["Ethnicity"] = [0, 1, 2, 3]

CATEGORY_CODES["EducationLevel"] = [0, 1, 2, 3]


# ============================================
# 3. HELPER FUNCTIONS
# ============================================

def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def save_json(data, path):

    with Path(path).open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            allow_nan=False
        )


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


def class_distribution(labels):

    counts = labels.value_counts()

    return {
        str(label): int(count)
        for label, count in counts.items()
    }


# ============================================
# 4. LOAD DATASET
# ============================================

def load_dataset():

    if not DATA_PATH.is_file():

        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    df.columns = df.columns.str.strip()

    if df.columns.duplicated().any():

        raise ValueError(
            "Duplicate column names detected"
        )

    missing_columns = sorted(
        set(EXPECTED_COLUMNS)
        - set(df.columns)
    )

    unexpected_columns = sorted(
        set(df.columns)
        - set(EXPECTED_COLUMNS)
    )

    if missing_columns or unexpected_columns:

        raise ValueError(
            f"Dataset schema mismatch.\n"
            f"Missing: {missing_columns}\n"
            f"Unexpected: {unexpected_columns}"
        )

    if len(df) != 2149:

        print(
            "Warning: row count differs "
            "from the published dataset."
        )

    labels = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    if (
        labels.isna().any()
        or not labels.isin([0, 1]).all()
        or set(labels.unique()) != {0, 1}
    ):

        raise ValueError(
            "Expected valid binary diagnosis labels"
        )

    df[TARGET] = labels.astype(int)

    print("\nDATASET LOADED SUCCESSFULLY")

    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("Full candidate features:", len(FULL_FEATURES))

    print(
        "Reduced candidate features:",
        len(REDUCED_FEATURES)
    )

    return df


# ============================================
# 5. DATASET INTEGRITY AUDIT
# ============================================

def audit_dataset(df):

    numeric = df[FULL_FEATURES].apply(
        pd.to_numeric,
        errors="coerce"
    )

    invalid_numeric = (
        df[FULL_FEATURES].notna()
        & numeric.isna()
    )

    infinite_values = np.isinf(
        numeric.to_numpy(dtype=float)
    )

    audit = {

        "total_records": int(len(df)),

        "total_columns": int(df.shape[1]),

        "missing_patient_ids": int(
            df["PatientID"].isna().sum()
        ),

        "duplicate_patient_ids": int(
            df["PatientID"].duplicated().sum()
        ),

        "duplicate_complete_rows": int(
            df.duplicated().sum()
        ),

        "duplicate_full_feature_rows": int(
            numeric.duplicated(
                subset=FULL_FEATURES
            ).sum()
        ),

        "duplicate_reduced_feature_rows": int(
            numeric.duplicated(
                subset=REDUCED_FEATURES
            ).sum()
        ),

        "invalid_numeric_entries": int(
            invalid_numeric.sum().sum()
        ),

        "infinite_values": int(
            infinite_values.sum()
        )
    }

    save_json(
        audit,
        RESULT_DIR / "dataset_integrity.json"
    )

    print("\nDATASET INTEGRITY")

    for key, value in audit.items():

        print(f"{key}: {value}")

    blocking_issues = [

        "missing_patient_ids",

        "duplicate_patient_ids",

        "duplicate_complete_rows",

        "duplicate_full_feature_rows",

        "duplicate_reduced_feature_rows",

        "invalid_numeric_entries",

        "infinite_values"
    ]

    if any(audit[key] > 0 for key in blocking_issues):

        raise RuntimeError(

            "Dataset integrity issues detected. "

            "Inspect dataset_integrity.json before "

            "creating independent data partitions."
        )

    return audit


# ============================================
# 6. FREEZE DATASET PARTITIONS
# ============================================

def create_split(df, dataset_hash):

    positions = np.arange(len(df))

    labels = df[TARGET].to_numpy()

    train_indices, temporary_indices = (
        train_test_split(

            positions,

            test_size=0.30,

            random_state=SEED,

            stratify=labels
        )
    )

    val_indices, test_indices = (
        train_test_split(

            temporary_indices,

            test_size=0.50,

            random_state=SEED,

            stratify=labels[temporary_indices]
        )
    )

    train_indices = np.sort(train_indices)

    val_indices = np.sort(val_indices)

    test_indices = np.sort(test_indices)

    all_indices = np.concatenate([

        train_indices,

        val_indices,

        test_indices
    ])

    if not np.array_equal(
        np.sort(all_indices),
        positions
    ):

        raise RuntimeError(
            "Invalid or overlapping partitions"
        )

    split = {

        "dataset_sha256": dataset_hash,

        "random_seed": SEED,

        "split_ratio": {
            "train": 0.70,
            "validation": 0.15,
            "test": 0.15
        },

        "stratified": True,

        "index_type": "zero_based_raw_row_position",

        "train_indices": train_indices.tolist(),

        "validation_indices": val_indices.tolist(),

        "test_indices": test_indices.tolist(),

        "test_status": "reserved"
    }

    # Do not overwrite a previously reserved split.
    if SPLIT_PATH.exists():

        with SPLIT_PATH.open(
            encoding="utf-8"
        ) as file:

            previous = json.load(file)

        if previous != split:

            raise RuntimeError(
                "Previously reserved split differs. "
                "Do not overwrite it."
            )

        print("\nReusing existing dataset partitions.")

    else:

        save_json(
            split,
            SPLIT_PATH
        )

    print("\nRESERVED DATASET PARTITIONS")

    print("Training:", len(train_indices))

    print("Validation:", len(val_indices))

    print("Test:", len(test_indices))

    return split


# ============================================
# 7. TRAINING FEATURE SUMMARY
# ============================================

def inspect_training_features(train):

    rows = []

    for feature in FULL_FEATURES:

        values = train[feature]

        observed = values.dropna()

        rows.append({

            "feature": feature,

            "dtype": str(values.dtype),

            "missing_values": int(
                values.isna().sum()
            ),

            "missing_percentage": float(
                values.isna().mean() * 100
            ),

            "unique_values": int(
                values.nunique()
            ),

            "minimum": (
                float(observed.min())
                if len(observed) else None
            ),

            "maximum": (
                float(observed.max())
                if len(observed) else None
            ),

            "mean": (
                float(observed.mean())
                if len(observed) else None
            ),

            "constant_or_empty": (
                values.nunique() <= 1
            ),

            "feature_type": (

                "categorical"

                if feature in CATEGORY_CODES

                else "continuous"
            )
        })

    summary = pd.DataFrame(rows)

    summary.to_csv(

        RESULT_DIR / "feature_summary.csv",

        index=False
    )

    train[FULL_FEATURES].describe().T.to_csv(

        RESULT_DIR / "descriptive_statistics.csv"
    )

    missing = summary[[

        "feature",

        "missing_values",

        "missing_percentage"

    ]].sort_values(

        "missing_values",

        ascending=False
    )

    missing.to_csv(

        RESULT_DIR / "missing_values.csv",

        index=False
    )

    return summary


# ============================================
# 8. RANGE AND CATEGORY VALIDATION
# ============================================

def validate_ranges(train):

    rows = []

    for feature, (lower, upper) in (
        NUMERIC_RANGES.items()
    ):

        values = train[feature]

        invalid = (

            values.notna()

            & (
                (values < lower)
                | (values > upper)
            )
        )

        rows.append({

            "feature": feature,

            "check_type": "numeric_range",

            "expected": f"{lower} to {upper}",

            "invalid_count": int(invalid.sum())
        })

    for feature, allowed in CATEGORY_CODES.items():

        values = train[feature]

        invalid = (

            values.notna()

            & ~values.isin(allowed)
        )

        rows.append({

            "feature": feature,

            "check_type": "category_code",

            "expected": str(allowed),

            "invalid_count": int(invalid.sum())
        })

    invalid_bp = (

        train["SystolicBP"].notna()

        & train["DiastolicBP"].notna()

        & (
            train["SystolicBP"]
            <= train["DiastolicBP"]
        )
    )

    rows.append({

        "feature": "BloodPressure",

        "check_type": "cross_feature_consistency",

        "expected": "SystolicBP > DiastolicBP",

        "invalid_count": int(invalid_bp.sum())
    })

    report = pd.DataFrame(rows)

    report.to_csv(

        RESULT_DIR / "range_validation.csv",

        index=False
    )

    print("\nTRAINING RANGE CHECKS")

    flagged = report[
        report["invalid_count"] > 0
    ]

    if flagged.empty:

        print("No range violations detected.")

    else:

        print(flagged.to_string(index=False))

    return report


# ============================================
# 9. STATISTICAL OUTLIER DETECTION
# ============================================

def detect_outliers(train):

    rows = []

    for feature in NUMERIC_RANGES:

        values = train[feature].dropna()

        if len(values) == 0:

            continue

        q1 = values.quantile(0.25)

        q3 = values.quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr

        upper = q3 + 1.5 * iqr

        outliers = (

            (values < lower)

            | (values > upper)
        )

        rows.append({

            "feature": feature,

            "q1": float(q1),

            "q3": float(q3),

            "iqr": float(iqr),

            "lower_bound": float(lower),

            "upper_bound": float(upper),

            "outlier_count": int(outliers.sum()),

            "outlier_percentage": float(
                outliers.mean() * 100
            )
        })

    report = pd.DataFrame(rows)

    report.to_csv(

        RESULT_DIR / "outlier_report.csv",

        index=False
    )

    return report


# ============================================
# 10. POTENTIAL DATA LEAKAGE AUDIT
# ============================================

def leakage_audit(train):

    # Exclude nominal category codes from
    # the linear correlation ranking.
    correlation_features = (
        list(NUMERIC_RANGES)
        + BINARY_FEATURES
    )

    correlations = train[

        correlation_features + [TARGET]

    ].corr(method="pearson")

    rows = []

    for feature in FULL_FEATURES:

        correlation = (

            correlations.loc[feature, TARGET]

            if feature in correlations.index

            else np.nan
        )

        diagnosis_related = feature in (
            COGNITIVE_FEATURES
            + SYMPTOM_FEATURES
        )

        rows.append({

            "feature": feature,

            "target_correlation": correlation,

            "absolute_correlation": abs(correlation),

            "requires_temporal_review": (
                diagnosis_related
            ),

            "included_in_reduced_configuration": (
                feature in REDUCED_FEATURES
            ),

            "assessment": (

                "Potentially diagnosis-related; "
                "verify prediction-time availability"

                if diagnosis_related

                else "Review provenance"
            )
        })

    report = pd.DataFrame(rows)

    report = report.sort_values(

        "absolute_correlation",

        ascending=False,

        na_position="last"
    )

    report.to_csv(

        RESULT_DIR / "leakage_audit.csv",

        index=False
    )

    return report, correlations


# ============================================
# 11. CLASS DISTRIBUTION PLOT
# ============================================

def plot_class_distribution(train):

    counts = train[TARGET].value_counts().sort_index()

    plt.figure(figsize=(7, 5))

    ax = plt.bar(

        ["Class 0", "Class 1"],

        [counts.get(0, 0), counts.get(1, 0)],

        color=["#4584ce", "#8b5cf6"]
    )

    plt.bar_label(ax)

    plt.xlabel("Diagnosis label")

    plt.ylabel("Training records")

    plt.title(
        "Alzheimer's Training Class Distribution"
    )

    save_figure("class_distribution.png")


# ============================================
# 12. MISSING VALUES PLOT
# ============================================

def plot_missing_values(summary):

    plot_df = summary.sort_values(

        "missing_values",

        ascending=True
    )

    plt.figure(figsize=(10, 10))

    plt.barh(

        plot_df["feature"],

        plot_df["missing_values"]
    )

    plt.xlabel("Missing values")

    plt.title(
        "Training Dataset Missing Values"
    )

    if plot_df["missing_values"].sum() == 0:

        plt.xlim(0, 1)

        plt.text(

            0.5,
            0.5,
            "No missing values",

            transform=plt.gca().transAxes,

            ha="center"
        )

    save_figure("missing_values.png")


# ============================================
# 13. CORRELATION HEATMAP
# ============================================

def plot_correlation(correlations):

    correlations.to_csv(

        RESULT_DIR / "correlation_matrix.csv"
    )

    plt.figure(figsize=(17, 15))

    sns.heatmap(

        correlations,

        cmap="coolwarm",

        center=0,

        vmin=-1,

        vmax=1,

        square=True
    )

    plt.title(

        "Training Feature Correlation Matrix\n"

        "Continuous and binary features"
    )

    save_figure("correlation_heatmap.png")


# ============================================
# 14. NUMERIC FEATURE DISTRIBUTIONS
# ============================================

def plot_numeric_distributions(train):

    features = list(NUMERIC_RANGES)

    fig, axes = plt.subplots(

        5,
        3,

        figsize=(16, 19)
    )

    for ax, feature in zip(
        axes.flat,
        features
    ):

        sns.histplot(

            data=train,

            x=feature,

            hue=TARGET,

            bins=20,

            element="step",

            stat="density",

            common_norm=False,

            ax=ax
        )

        ax.set_title(feature)

    fig.suptitle(

        "Training Feature Distributions by Diagnosis",

        y=1.0
    )

    save_figure("numeric_distributions.png")


# ============================================
# 15. NUMERIC BOXPLOTS
# ============================================

def plot_boxplots(train):

    features = list(NUMERIC_RANGES)

    fig, axes = plt.subplots(

        5,
        3,

        figsize=(16, 19)
    )

    for ax, feature in zip(
        axes.flat,
        features
    ):

        sns.boxplot(

            data=train,

            x=TARGET,

            y=feature,

            ax=ax
        )

        ax.set_title(feature)

    fig.suptitle(

        "Training Feature Boxplots by Diagnosis",

        y=1.0
    )

    save_figure("numeric_boxplots.png")


# ============================================
# 16. FEATURE-TARGET CORRELATION
# ============================================

def plot_target_correlation(correlations):

    target = correlations[TARGET].drop(
        TARGET
    ).dropna().sort_values()

    colours = [

        "#e05270" if value > 0

        else "#4584ce"

        for value in target
    ]

    plt.figure(figsize=(10, 12))

    plt.barh(

        target.index,

        target.values,

        color=colours
    )

    plt.axvline(
        0,
        linestyle="--"
    )

    plt.xlabel("Pearson correlation")

    plt.title(

        "Training Feature Association "
        "with Diagnosis Label"
    )

    save_figure("target_correlation.png")


# ============================================
# 17. COGNITIVE FEATURE ANALYSIS
# ============================================

def plot_cognitive_assessments(train):

    features = [

        "MMSE",

        "FunctionalAssessment",

        "ADL"
    ]

    fig, axes = plt.subplots(

        1,
        3,

        figsize=(15, 5)
    )

    for ax, feature in zip(
        axes,
        features
    ):

        sns.violinplot(

            data=train,

            x=TARGET,

            y=feature,

            cut=0,

            inner="quartile",

            ax=ax
        )

        ax.set_title(feature)

    fig.suptitle(

        "Training Cognitive and Functional Assessments"
    )

    save_figure("cognitive_assessments.png")


# ============================================
# 18. CATEGORICAL FEATURE ANALYSIS
# ============================================

def analyse_categories(train):

    rows = []

    for feature, allowed in CATEGORY_CODES.items():

        for category in allowed:

            subset = train[
                train[feature] == category
            ]

            count = len(subset)

            positive = int(subset[TARGET].sum())

            rows.append({

                "feature": feature,

                "category": category,

                "records": count,

                "negative_records": count - positive,

                "positive_records": positive,

                "positive_label_fraction": (

                    positive / count

                    if count else None
                )
            })

    report = pd.DataFrame(rows)

    report.to_csv(

        RESULT_DIR / "categorical_analysis.csv",

        index=False
    )

    medical = report[

        report["feature"].isin(MEDICAL_FEATURES)

        & (report["category"] == 1)
    ]

    plt.figure(figsize=(10, 6))

    plt.barh(

        medical["feature"],

        medical["positive_label_fraction"]
    )

    plt.xlim(0, 1)

    plt.xlabel(
        "Fraction with positive diagnosis label"
    )

    plt.title(
        "Training Medical History Associations"
    )

    save_figure("medical_history_analysis.png")


# ============================================
# 19. MAIN PIPELINE
# ============================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--license",

        default="unverified",

        help="Licence confirmed from the dataset page"
    )

    args = parser.parse_args()

    print("=" * 60)

    print("QUANTUMMED AI - ALZHEIMER'S DATASET")

    print("=" * 60)

    dataset_hash = sha256(DATA_PATH)

    df = load_dataset()

    audit = audit_dataset(df)

    split = create_split(

        df,

        dataset_hash
    )

    # Detailed EDA is restricted to training records.
    train = df.iloc[

        split["train_indices"]

    ].copy()

    train[FULL_FEATURES] = train[
        FULL_FEATURES
    ].apply(pd.to_numeric, errors="raise")

    summary = inspect_training_features(train)

    ranges = validate_ranges(train)

    outliers = detect_outliers(train)

    leakage, correlations = leakage_audit(train)

    # Generate research figures.
    plot_class_distribution(train)

    plot_missing_values(summary)

    plot_correlation(correlations)

    plot_numeric_distributions(train)

    plot_boxplots(train)

    plot_target_correlation(correlations)

    plot_cognitive_assessments(train)

    analyse_categories(train)

    # ========================================
    # 20. SAVE DATASET METADATA
    # ========================================

    metadata = {

        "project": "QuantumMed AI",

        "disease": "alzheimers",

        "dataset": "Alzheimer's Disease Dataset",

        "dataset_author": "Rabie El Kharoua",

        "dataset_year": 2024,

        "dataset_type": "synthetic_tabular",

        "dataset_source": DATASET_URL,

        "dataset_license": args.license,

        "dataset_sha256": dataset_hash,

        "dataset_path": str(
            DATA_PATH.relative_to(ROOT)
        ),

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "total_records": int(len(df)),

        "total_columns": int(df.shape[1]),

        "target": TARGET,

        "target_mapping": {

            "0": "Negative diagnosis label",

            "1": "Positive diagnosis label"
        },

        "excluded_columns": ADMIN_COLUMNS,

        "feature_configurations": {

            "full_assessment": FULL_FEATURES,

            "reduced_screening": REDUCED_FEATURES
        },

        "full_feature_count": len(FULL_FEATURES),

        "reduced_feature_count": len(
            REDUCED_FEATURES
        ),

        "continuous_features": list(
            NUMERIC_RANGES
        ),

        "categorical_features": list(
            CATEGORY_CODES
        ),

        "numeric_ranges": NUMERIC_RANGES,

        "category_codes": CATEGORY_CODES,

        "potentially_diagnosis_related_features": (

            COGNITIVE_FEATURES

            + SYMPTOM_FEATURES
        ),

        "random_seed": SEED,

        "split_file": str(
            SPLIT_PATH.relative_to(ROOT)
        ),

        "split_file_sha256": sha256(SPLIT_PATH),

        "samples": {

            "train": len(split["train_indices"]),

            "validation": len(
                split["validation_indices"]
            ),

            "test": len(split["test_indices"])
        },

        "training_class_distribution": (
            class_distribution(train[TARGET])
        ),

        "dataset_integrity": audit,

        "training_missing_values": int(
            summary["missing_values"].sum()
        ),

        "training_range_violations": int(
            ranges["invalid_count"].sum()
        ),

        "eda_partition": "train",

        "test_set_status": "reserved",

        "preprocessing_fitted": False,

        "model_training_completed": False,

        "research_only": True
    }

    save_json(

        metadata,

        METADATA_DIR / "alzheimers_metadata.json"
    )

    # ========================================
    # 21. GENERATE EDA REPORT
    # ========================================

    report = [

        "# QuantumMed AI - Alzheimer's Dataset",

        "",

        "## Dataset provenance",

        f"- Source: {DATASET_URL}",

        "- Data type: Synthetic tabular dataset",

        f"- Licence: {args.license}",

        f"- Records: {len(df)}",

        f"- Columns: {df.shape[1]}",

        "",

        "## Reserved partitions",

        f"- Training: {len(split['train_indices'])}",

        f"- Validation: {len(split['validation_indices'])}",

        f"- Test: {len(split['test_indices'])}",

        "",

        "## Feature configurations",

        f"- Full assessment: {len(FULL_FEATURES)}",

        f"- Reduced screening: {len(REDUCED_FEATURES)}",

        "",

        "## Training data quality",

        f"- Missing values: "
        f"{summary['missing_values'].sum()}",

        f"- Range violations: "
        f"{ranges['invalid_count'].sum()}",

        f"- IQR flags across features: "
        f"{outliers['outlier_count'].sum()}",

        "",

        "## Leakage considerations",

        "- Exclude PatientID and DoctorInCharge.",

        "- Review cognitive and symptom availability.",

        "- Correlation does not prove leakage or causation.",

        "- Diagnosis-generation rules may be synthetic.",

        "",

        "## Figures",

        "![Class distribution](figures/class_distribution.png)",

        "![Correlation](figures/correlation_heatmap.png)",

        "![Cognitive scores](figures/cognitive_assessments.png)",

        "![Target correlation](figures/target_correlation.png)",

        "",

        "## Limitations",

        "- Not a validated clinical diagnostic dataset.",

        "- No longitudinal outcome or prediction horizon.",

        "- No preprocessing or model training performed.",

        "- Detailed EDA restricted to training records.",

        "",

        "**Research and educational use only.**"
    ]

    (RESULT_DIR / "eda_report.md").write_text(

        "\n".join(report),

        encoding="utf-8"
    )

    # ========================================
    # 22. FINAL SUMMARY
    # ========================================

    print("\n" + "=" * 60)

    print("ALZHEIMER'S EDA SUMMARY")

    print("=" * 60)

    print(

        "Training class distribution:",

        class_distribution(train[TARGET])
    )

    print(

        "Training missing values:",

        int(summary["missing_values"].sum())
    )

    print("\nTOP FEATURE-TARGET CORRELATIONS")

    print(

        leakage[[
            "feature",
            "target_correlation"
        ]].head(10).to_string(index=False)
    )

    print("\nMetadata:", METADATA_DIR)

    print("EDA reports:", RESULT_DIR)

    print("Figures:", FIGURE_DIR)

    print("Test partition: RESERVED")

    print("\nPhase 1 Step 1 completed successfully.")


if __name__ == "__main__":

    main()
