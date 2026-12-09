
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pennylane as qml
import torch

from hybrid_model import (
    CardiovascularHybridClassifier
)


ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = (

    ROOT / "artifacts"

    / "cardiovascular"

    / "quantum_models"

    / "cardiovascular_hybrid_best.pth"
)

DATA_PATH = (

    ROOT / "datasets"

    / "processed"

    / "cardiovascular"

    / "classical"

    / "cardio_validation.csv"
)

PREDICTION_PATH = (

    ROOT / "research"

    / "results"

    / "cardiovascular"

    / "hybrid"

    / "validation_predictions.csv"
)


# ============================================
# 1. LOAD CHECKPOINT
# ============================================

checkpoint = torch.load(

    MODEL_PATH,

    map_location="cpu",

    weights_only=True
)

if (
    checkpoint["pennylane_version"]
    != str(qml.__version__)
    or checkpoint["torch_version"]
    != str(torch.__version__)
):

    raise RuntimeError(
        "Use the original training environment"
    )


# ============================================
# 2. VERIFY VALIDATION DATA
# ============================================

current_hash = hashlib.sha256(
    DATA_PATH.read_bytes()
).hexdigest()

assert current_hash == checkpoint[
    "validation_sha256"
], "Validation dataset has changed"


# ============================================
# 3. RECONSTRUCT MODEL
# ============================================

model = CardiovascularHybridClassifier(

    input_features=checkpoint[
        "input_features"
    ],

    num_qubits=checkpoint[
        "num_qubits"
    ],

    num_layers=checkpoint[
        "num_layers"
    ]
)

model.load_state_dict(

    checkpoint["model_state_dict"]
)

model.eval()


# ============================================
# 4. LOAD VALIDATION FEATURES
# ============================================

df = pd.read_csv(DATA_PATH)

features = checkpoint[
    "feature_columns"
]

X = torch.tensor(

    df[features].head(16).to_numpy(),

    dtype=torch.float32
)

actual = df["cardio"].head(16).to_numpy()


# ============================================
# 5. GENERATE PREDICTIONS
# ============================================

probabilities = model.predict_proba(
    X
).numpy()

predicted = (

    probabilities >= checkpoint[
        "classification_threshold"
    ]

).astype(int)


# ============================================
# 6. VERIFY PREDICTION CONSISTENCY
# ============================================

saved = pd.read_csv(PREDICTION_PATH)

saved = saved.set_index(

    "sample_index",

    verify_integrity=True

).loc[np.arange(len(X))]

assert np.array_equal(

    actual,

    saved["actual"].to_numpy()
)

assert np.allclose(

    probabilities,

    saved["positive_probability"].to_numpy(),

    atol=1e-5
)

assert probabilities.shape == (16,)

assert np.isfinite(probabilities).all()

assert np.all(

    (probabilities >= 0)

    & (probabilities <= 1)
)

assert sum(

    p.numel()

    for p in model.parameters()

) == 517


# ============================================
# 7. PRINT RESULTS
# ============================================

print("\nHYBRID MODEL LOADED SUCCESSFULLY")

print(
    "Best epoch:",
    checkpoint["best_epoch"]
)

print(
    "Total parameters:",
    checkpoint["total_parameters"]
)

print(
    "Quantum parameters:",
    checkpoint["quantum_parameters"]
)

for i in range(5):

    print(f"\nSample {i + 1}")

    print("Actual:", actual[i])

    print("Prediction:", predicted[i])

    print(
        "Positive probability:",
        round(float(probabilities[i]), 4)
    )

print("\nValidation dataset integrity passed.")

print("Prediction consistency passed.")

print("Hybrid model verification successful.")
