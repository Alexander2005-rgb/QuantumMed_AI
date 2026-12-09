
import sys
import json
import hashlib

from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    MinMaxScaler,
    FunctionTransformer
)
from sklearn.decomposition import PCA


# ============================================
# 1. PROJECT CONFIGURATION
# ============================================

ROOT = Path(__file__).resolve().parents[3]

sys.path.insert(0, str(ROOT))

from backend.ml.alzheimers.feature_cleaning import (
    clean_features
)

RAW_PATH = (
    ROOT / "datasets" / "raw"
    / "alzheimers"
    / "alzheimers_disease_data.csv"
)

METADATA_DIR = ROOT / "datasets" / "metadata"

SOURCE_METADATA_PATH = (
    METADATA_DIR / "alzheimers_metadata.json"
)

SPLIT_PATH = (
    METADATA_DIR / "alzheimers_split_indices.json"
)

OUTPUT_METADATA_PATH = (
    METADATA_DIR / "alzheimers_preprocessing.json"
)

PROCESSED_DIR = (
    ROOT / "datasets" / "processed"
    / "alzheimers"
)

ARTEFACT_DIR = (
    ROOT / "artifacts" / "alzheimers"
    / "preprocessors"
)

RESULT_DIR = (
    ROOT / "research" / "results"
    / "alzheimers" / "preprocessing"
)

TARGET = "Diagnosis"

SEED = 42
NUM_QUBITS = 4

CONFIGURATIONS = [
    "full_assessment",
    "reduced_screening"
]

QUANTUM_FEATURES = [
    f"q_feature_{i}"
    for i in range(NUM_QUBITS)
]


# ============================================
# 2. UTILITY FUNCTIONS
# ============================================

def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def read_json(path):

    with Path(path).open(
        encoding="utf-8"
    ) as file:

        return json.load(file)


def save_json(data, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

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


def relative_path(path):

    return Path(path).relative_to(ROOT).as_posix()


def file_information(path):

    return {
        "path": relative_path(path),
        "sha256": sha256(path)
    }


def save_csv(df, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        path,
        index=False
    )

    return file_information(path)


# ============================================
# 3. LOAD AND VERIFY EXISTING PARTITIONS
# ============================================

def load_reserved_dataset():

    metadata = read_json(
        SOURCE_METADATA_PATH
    )

    split = read_json(SPLIT_PATH)

    dataset_hash = sha256(RAW_PATH)

    if dataset_hash != metadata[
        "dataset_sha256"
    ]:

        raise RuntimeError(
            "Raw dataset has changed since EDA."
        )

    if dataset_hash != split[
        "dataset_sha256"
    ]:

        raise RuntimeError(
            "Dataset and split hashes differ."
        )

    if sha256(SPLIT_PATH) != metadata[
        "split_file_sha256"
    ]:

        raise RuntimeError(
            "Reserved split file has changed."
        )

    if split["index_type"] != (
        "zero_based_raw_row_position"
    ):

        raise RuntimeError(
            "Unsupported split index type."
        )

    if split["test_status"] != "reserved":

        raise RuntimeError(
            "Expected a reserved test partition."
        )

    if (
        metadata["random_seed"] != SEED
        or split["random_seed"] != SEED
    ):

        raise ValueError(
            "Random seed mismatch."
        )

    df = pd.read_csv(RAW_PATH)

    df.columns = df.columns.str.strip()

    if len(df) != metadata["total_records"]:

        raise ValueError(
            "Dataset record count mismatch."
        )

    if df.columns.duplicated().any():

        raise ValueError(
            "Duplicate column names."
        )

    labels = pd.to_numeric(
        df[TARGET],
        errors="raise"
    )

    if not labels.isin([0, 1]).all():

        raise ValueError(
            "Invalid target labels."
        )

    df[TARGET] = labels.astype(int)

    indices = {}

    for name in [
        "train",
        "validation",
        "test"
    ]:

        raw_indices = split[
            f"{name}_indices"
        ]

        if not all(
            type(i) is int
            for i in raw_indices
        ):

            raise ValueError(
                "Split indices must be integers."
            )

        values = np.asarray(
            raw_indices,
            dtype=np.int64
        )

        if (
            len(values) == 0
            or np.any(values < 0)
            or np.any(values >= len(df))
        ):

            raise ValueError(
                f"Invalid indices: {name}"
            )

        if len(values) != len(np.unique(values)):

            raise ValueError(
                f"Duplicate indices: {name}"
            )

        if len(values) != metadata[
            "samples"
        ][name]:

            raise ValueError(
                f"Split count mismatch: {name}"
            )

        indices[name] = values

    combined = np.concatenate(
        list(indices.values())
    )

    if not np.array_equal(
        np.sort(combined),
        np.arange(len(df))
    ):

        raise ValueError(
            "Partitions overlap or omit records."
        )

    # Check patient identifiers.
    if (
        df["PatientID"].isna().any()
        or df["PatientID"].duplicated().any()
    ):

        raise ValueError(
            "Patient identifier integrity failed."
        )

    partitions = {

        name: df.iloc[positions].copy()

        for name, positions in indices.items()
    }

    print("\nReserved partitions verified.")

    for name, partition in partitions.items():

        print(
            f"{name}: {len(partition)} records"
        )

    return metadata, partitions


# ============================================
# 4. BUILD PREPROCESSING PIPELINE
# ============================================

def build_preprocessor(features, metadata):

    numeric_ranges = {

        feature: bounds

        for feature, bounds in metadata[
            "numeric_ranges"
        ].items()

        if feature in features
    }

    category_codes = {

        feature: codes

        for feature, codes in metadata[
            "category_codes"
        ].items()

        if feature in features
    }

    numeric_features = [

        feature for feature in features

        if feature in numeric_ranges
    ]

    binary_features = [

        feature for feature in features

        if category_codes.get(feature)
        == [0, 1]
    ]

    categorical_features = [

        feature for feature in features

        if feature in category_codes

        and feature not in binary_features
    ]

    grouped_features = (
        numeric_features
        + binary_features
        + categorical_features
    )

    if (
        len(grouped_features) != len(features)
        or set(grouped_features) != set(features)
    ):

        raise ValueError(
            "Feature type definitions are incomplete."
        )

    # Continuous variables.
    numeric_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "scaler",
            StandardScaler()
        )
    ])

    # Binary variables.
    binary_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        )
    ])

    # Multicategory variables.
    categorical_pipeline = Pipeline([

        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),

        (
            "encoder",
            OneHotEncoder(

                categories=[
                    category_codes[feature]

                    for feature in
                    categorical_features
                ],

                handle_unknown="ignore",

                sparse_output=False,

                dtype=np.float64
            )
        )
    ])

    transformer = ColumnTransformer(

        transformers=[

            (
                "numeric",
                numeric_pipeline,
                numeric_features
            ),

            (
                "binary",
                binary_pipeline,
                binary_features
            ),

            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        ],

        remainder="drop",

        verbose_feature_names_out=True
    )

    # Save cleaning inside the fitted pipeline.
    cleaner = FunctionTransformer(

        func=clean_features,

        kw_args={

            "numeric_ranges": numeric_ranges,

            "category_codes": category_codes
        },

        validate=False,

        feature_names_out="one-to-one"
    )

    preprocessor = Pipeline([

        ("cleaner", cleaner),

        ("transformer", transformer)
    ])

    feature_groups = {

        "numeric": numeric_features,

        "binary": binary_features,

        "categorical": categorical_features
    }

    return preprocessor, feature_groups


# ============================================
# 5. SAVE TRAINING CLEANING REPORT
# ============================================


def generate_cleaning_report(
    X_train,
    preprocessor,
    result_path
):

    # Apply cleaning directly without requiring
    # a fitted FunctionTransformer.
    cleaned = clean_features(
        X_train,
        **preprocessor.named_steps["cleaner"].kw_args
    )

    rows = []

    for feature in X_train.columns:

        before = X_train[feature]
        after = cleaned[feature]

        new_missing = (
            before.notna() & after.isna()
        )

        rows.append({
            "feature": feature,
            "missing_before_cleaning": int(
                before.isna().sum()
            ),
            "invalid_values_marked_missing": int(
                new_missing.sum()
            ),
            "missing_after_cleaning": int(
                after.isna().sum()
            )
        })

    report = pd.DataFrame(rows)

    report.to_csv(
        result_path / "cleaning_report.csv",
        index=False
    )

    empty_features = cleaned.columns[
        cleaned.isna().all()
    ].tolist()

    if empty_features:
        raise ValueError(
            f"Entirely missing training features: "
            f"{empty_features}"
        )

    print(
        "Training values marked missing:",
        int(
            report[
                "invalid_values_marked_missing"
            ].sum()
        )
    )

    return report



# ============================================
# 6. PCA VISUALISATION
# ============================================

def save_pca_results(
    pca,
    train_components,
    y_train,
    result_path
):

    ratios = pca.explained_variance_ratio_

    report = pd.DataFrame({

        "component": [

            f"PC{i + 1}"

            for i in range(NUM_QUBITS)
        ],

        "explained_variance": (
            pca.explained_variance_
        ),

        "explained_variance_ratio": ratios,

        "cumulative_variance": np.cumsum(
            ratios
        )
    })

    report.to_csv(

        result_path / "pca_variance.csv",

        index=False
    )

    # Explained variance plot.
    plt.figure(figsize=(8, 5))

    plt.bar(

        report["component"],

        ratios * 100
    )

    plt.xlabel("Principal component")

    plt.ylabel("Explained variance (%)")

    plt.title(
        "Alzheimer's Training PCA Variance"
    )

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(

        result_path / "pca_explained_variance.png",

        dpi=300
    )

    plt.close()

    # Training-only PCA scatter plot.
    plt.figure(figsize=(8, 6))

    for label in [0, 1]:

        mask = y_train == label

        plt.scatter(

            train_components[mask, 0],

            train_components[mask, 1],

            alpha=0.6,

            s=18,

            label=f"Class {label}"
        )

    plt.xlabel("Principal Component 1")

    plt.ylabel("Principal Component 2")

    plt.title(
        "Alzheimer's Training PCA Projection"
    )

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        result_path / "pca_projection.png",

        dpi=300
    )

    plt.close()


# ============================================
# 7. PREPARE ONE FEATURE CONFIGURATION
# ============================================

def prepare_configuration(
    config_name,
    metadata,
    partitions
):

    print("\n" + "=" * 55)

    print("CONFIGURATION:", config_name)

    print("=" * 55)

    features = metadata[
        "feature_configurations"
    ][config_name]

    if len(features) != len(set(features)):

        raise ValueError(
            "Duplicate input feature definitions."
        )

    prohibited = {

        "PatientID",

        "DoctorInCharge",

        TARGET
    }

    if prohibited.intersection(features):

        raise ValueError(
            "Identifier or target leakage detected."
        )

    # Configuration-specific output directories.
    original_dir = (
        PROCESSED_DIR / "original" / config_name
    )

    classical_dir = (
        PROCESSED_DIR / "classical" / config_name
    )

    quantum_dir = (
        PROCESSED_DIR / "quantum" / config_name
    )

    artefact_path = (
        ARTEFACT_DIR / config_name
    )

    result_path = (
        RESULT_DIR / config_name
    )

    for directory in [

        original_dir,
        classical_dir,
        quantum_dir,
        artefact_path,
        result_path
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    # Preserve exact original row order.
    X = {

        name: partition[features].copy()

        for name, partition in partitions.items()
    }

    y = {

        name: partition[TARGET].to_numpy(
            dtype=int
        )

        for name, partition in partitions.items()
    }

    if set(np.unique(y["train"])) != {0, 1}:

        raise ValueError(
            "Both training classes are required."
        )

    print("Original feature count:", len(features))

    # ========================================
    # 8. FIT CLASSICAL PREPROCESSING
    # ========================================

    preprocessor, feature_groups = (
        build_preprocessor(
            features,
            metadata
        )
    )

    cleaning_report = generate_cleaning_report(

        X["train"],

        preprocessor,

        result_path
    )

    # ONLY training data is used for fitting.
    X_train_classical = (
        preprocessor.fit_transform(X["train"])
    )

    classical = {

        "train": X_train_classical
    }

    # Validation and test use transform only.
    for name in ["validation", "test"]:

        classical[name] = (
            preprocessor.transform(X[name])
        )

    classical_columns = (

        preprocessor.named_steps[
            "transformer"
        ].get_feature_names_out().tolist()
    )

    encoded_dimension = len(classical_columns)

    expected_dimension = (

        len(feature_groups["numeric"])

        + len(feature_groups["binary"])

        + sum(

            len(
                metadata["category_codes"][feature]
            )

            for feature in
            feature_groups["categorical"]
        )
    )

    if encoded_dimension != expected_dimension:

        raise ValueError(
            "Unexpected encoded feature dimension."
        )

    for name, values in classical.items():

        if values.shape != (
            len(X[name]),
            encoded_dimension
        ):

            raise ValueError(
                f"Invalid classical shape: {name}"
            )

        if not np.isfinite(values).all():

            raise ValueError(
                f"Non-finite features: {name}"
            )

    print(
        "Encoded feature count:",
        encoded_dimension
    )

    # ========================================
    # 9. FIT FOUR-COMPONENT PCA
    # ========================================

    pca = PCA(

        n_components=NUM_QUBITS,

        svd_solver="full"
    )

    train_components = pca.fit_transform(

        classical["train"]
    )

    if (
        not np.isfinite(
            pca.explained_variance_ratio_
        ).all()

        or np.any(pca.explained_variance_ <= 0)
    ):

        raise ValueError(
            "Insufficient valid PCA components."
        )

    components = {

        "train": train_components
    }

    for name in ["validation", "test"]:

        components[name] = pca.transform(

            classical[name]
        )

    explained_variance = float(

        pca.explained_variance_ratio_.sum()
    )

    print("PCA components:", NUM_QUBITS)

    print(

        "Total explained variance:",

        f"{explained_variance * 100:.2f}%"
    )

    # ========================================
    # 10. QUANTUM ANGLE SCALING
    # ========================================

    angle_scaler = MinMaxScaler(

        feature_range=(0.0, float(np.pi)),

        clip=True
    )

    angle_scaler.fit(
        components["train"]
    )

    quantum = {

        name: angle_scaler.transform(values)

        for name, values in components.items()
    }

    for name, values in quantum.items():

        if values.shape != (
            len(X[name]),
            NUM_QUBITS
        ):

            raise ValueError(
                f"Invalid quantum shape: {name}"
            )

        if not np.isfinite(values).all():

            raise ValueError(
                f"Invalid quantum features: {name}"
            )

        if (
            np.any(values < -1e-10)

            or np.any(values > np.pi + 1e-10)
        ):

            raise ValueError(
                "Quantum angles outside [0, pi]."
            )

    # ========================================
    # 11. SAVE PREPROCESSING ARTEFACTS
    # ========================================

    saved_artefacts = {}

    artefacts = {

        "preprocessor": (

            preprocessor,

            "alzheimers_preprocessor.joblib"
        ),

        "pca": (

            pca,

            "alzheimers_pca.joblib"
        ),

        "angle_scaler": (

            angle_scaler,

            "alzheimers_angle_scaler.joblib"
        )
    }

    for name, (obj, filename) in artefacts.items():

        path = artefact_path / filename

        joblib.dump(obj, path)

        saved_artefacts[name] = (
            file_information(path)
        )

    # ========================================
    # 12. SAVE PROCESSED DATASETS
    # ========================================

    saved_datasets = {}

    for name in [
        "train",
        "validation",
        "test"
    ]:

        # Classical dataset.
        classical_df = pd.DataFrame(

            classical[name],

            columns=classical_columns
        )

        classical_df[TARGET] = y[name]

        classical_path = (

            classical_dir

            / f"alzheimers_{name}.csv"
        )

        classical_info = save_csv(

            classical_df,

            classical_path
        )

        # Quantum dataset.
        quantum_df = pd.DataFrame(

            quantum[name],

            columns=QUANTUM_FEATURES
        )

        quantum_df[TARGET] = y[name]

        quantum_path = (

            quantum_dir

            / f"alzheimers_{name}_quantum.csv"
        )

        quantum_info = save_csv(

            quantum_df,

            quantum_path
        )

        # Ensure identical label ordering.
        if not np.array_equal(

            classical_df[TARGET].to_numpy(),

            quantum_df[TARGET].to_numpy()
        ):

            raise RuntimeError(
                "Classical/quantum labels differ."
            )

        saved_datasets[name] = {

            "records": len(classical_df),

            "classical": classical_info,

            "quantum": quantum_info
        }

        # Preserve original-feature training and
        # validation data for SHAP explanations.
        if name in ["train", "validation"]:

            original_df = X[name].copy()

            original_df[TARGET] = y[name]

            original_path = (

                original_dir

                / f"alzheimers_{name}_original.csv"
            )

            saved_datasets[name]["original"] = (
                save_csv(
                    original_df,
                    original_path
                )
            )

        print(

            f"{name.capitalize()}: "

            f"classical {classical[name].shape}, "

            f"quantum {quantum[name].shape}"
        )

    # ========================================
    # 13. VERIFY SAVED ARTEFACTS
    # ========================================

    loaded_preprocessor = joblib.load(

        artefact_path
        / "alzheimers_preprocessor.joblib"
    )

    loaded_pca = joblib.load(

        artefact_path
        / "alzheimers_pca.joblib"
    )

    loaded_angle_scaler = joblib.load(

        artefact_path
        / "alzheimers_angle_scaler.joblib"
    )

    sample = X["validation"].head(10)

    reproduced_classical = (
        loaded_preprocessor.transform(sample)
    )

    reproduced_quantum = (
        loaded_angle_scaler.transform(

            loaded_pca.transform(
                reproduced_classical
            )
        )
    )

    np.testing.assert_allclose(

        reproduced_classical,

        classical["validation"][:len(sample)],

        atol=1e-7
    )

    np.testing.assert_allclose(

        reproduced_quantum,

        quantum["validation"][:len(sample)],

        atol=1e-7
    )

    print("Saved artefact verification passed.")

    # ========================================
    # 14. SAVE TRAINING PCA FIGURES
    # ========================================

    save_pca_results(

        pca,

        train_components,

        y["train"],

        result_path
    )

    # ========================================
    # 15. CONFIGURATION METADATA
    # ========================================

    config_metadata = {

        "configuration": config_name,

        "raw_feature_count": len(features),

        "raw_feature_order": features,

        "classical_feature_count": (
            encoded_dimension
        ),

        "classical_feature_order": (
            classical_columns
        ),

        "feature_groups": feature_groups,

        "quantum_feature_count": NUM_QUBITS,

        "quantum_feature_order": (
            QUANTUM_FEATURES
        ),

        "pca_explained_variance_ratio": (

            pca.explained_variance_ratio_.tolist()
        ),

        "total_explained_variance": (
            explained_variance
        ),

        "angle_range": [
            0.0,
            float(np.pi)
        ],

        "angle_clipping": True,

        "training_invalid_values_masked": int(

            cleaning_report[
                "invalid_values_marked_missing"
            ].sum()
        ),

        "datasets": saved_datasets,

        "artefacts": saved_artefacts,

        "preprocessing_fitted_on": "train",

        "pca_fitted_on": "train",

        "angle_scaler_fitted_on": "train",

        "test_status": (
            "Transformed only; reserved "
            "for final model evaluation"
        ),

        "research_only": True
    }

    save_json(

        config_metadata,

        result_path / "preprocessing_metadata.json"
    )

    return config_metadata


# ============================================
# 16. MAIN PREPROCESSING PIPELINE
# ============================================

def main():

    if OUTPUT_METADATA_PATH.exists():

        raise RuntimeError(

            "Preprocessing is already recorded. "

            "Do not overwrite artefacts used by "
            "existing trained models."
        )

    print("=" * 60)

    print(
        "QUANTUMMED AI - ALZHEIMER'S PREPROCESSING"
    )

    print("=" * 60)

    metadata, partitions = (
        load_reserved_dataset()
    )

    full = metadata[
        "feature_configurations"
    ]["full_assessment"]

    reduced = metadata[
        "feature_configurations"
    ]["reduced_screening"]

    if (
        len(full) != 32
        or len(reduced) != 22
        or not set(reduced).issubset(full)
    ):

        raise ValueError(
            "Invalid experimental configurations."
        )

    diagnosis_related = metadata[
        "potentially_diagnosis_related_features"
    ]

    if set(reduced).intersection(
        diagnosis_related
    ):

        raise ValueError(
            "Reduced configuration contains "
            "excluded diagnosis-related features."
        )

    results = {}

    for config_name in CONFIGURATIONS:

        results[config_name] = (
            prepare_configuration(

                config_name,

                metadata,

                partitions
            )
        )

    # ========================================
    # 17. FINAL PREPROCESSING METADATA
    # ========================================

    output_metadata = {

        "project": "QuantumMed AI",

        "disease": "alzheimers",

        "dataset_type": metadata[
            "dataset_type"
        ],

        "dataset_license": metadata[
            "dataset_license"
        ],

        "dataset_sha256": sha256(RAW_PATH),

        "source_metadata_sha256": sha256(
            SOURCE_METADATA_PATH
        ),

        "split_sha256": sha256(SPLIT_PATH),

        "cleaning_source_sha256": sha256(

            ROOT / "backend" / "ml"

            / "alzheimers" / "feature_cleaning.py"
        ),

        "preprocessing_source_sha256": sha256(
            __file__
        ),

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "target": TARGET,

        "random_seed": SEED,

        "num_qubits": NUM_QUBITS,

        "samples": {

            name: len(partition)

            for name, partition in partitions.items()
        },

        "configurations": results,

        "preprocessing_fitted_on": "train",

        "test_used_for_fitting": False,

        "test_used_for_model_selection": False,

        "test_used_for_evaluation": False,

        "versions": {

            name: version(name)

            for name in [

                "numpy",

                "pandas",

                "scikit-learn",

                "joblib"
            ]
        },

        "research_only": True
    }

    save_json(

        output_metadata,

        OUTPUT_METADATA_PATH
    )

    # ========================================
    # 18. FINAL SUMMARY
    # ========================================

    print("\n" + "=" * 60)

    print("ALZHEIMER'S PREPROCESSING SUMMARY")

    print("=" * 60)

    for name, result in results.items():

        print("\nConfiguration:", name)

        print(

            "Raw features:",

            result["raw_feature_count"]
        )

        print(

            "Classical features:",

            result["classical_feature_count"]
        )

        print(

            "Quantum features:",

            result["quantum_feature_count"]
        )

        print(

            "PCA explained variance:",

            round(

                result["total_explained_variance"]
                * 100,

                2
            ),

            "%"
        )

    print("\nPreprocessing metadata:")

    print(OUTPUT_METADATA_PATH)

    print("\nTest partition remains reserved.")

    print(
        "Phase 1 Step 2 completed successfully."
    )


if __name__ == "__main__":

    main()
