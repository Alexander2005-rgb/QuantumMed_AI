
from pathlib import Path

import numpy as np
import pandas as pd

from vqc_model import CardiovascularVQC


ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = (

    ROOT / "artifacts"

    / "cardiovascular"

    / "quantum_models"

    / "cardiovascular_vqc.joblib"
)

DATA_PATH = (

    ROOT / "research"

    / "results"

    / "cardiovascular"

    / "qsvm"

    / "quantum_validation_subset.csv"
)

model = CardiovascularVQC.load(
    MODEL_PATH
)

df = pd.read_csv(DATA_PATH)

features = [
    f"q_feature_{i}"
    for i in range(4)
]

X = df[features].head(5).to_numpy()

actual = df["cardio"].head(5).to_numpy()

probabilities = model.predict_proba(X)

predictions = (
    probabilities[:, 1] >= 0.5
).astype(int)

assert probabilities.shape == (5, 2)

assert np.isfinite(probabilities).all()

assert np.allclose(
    probabilities.sum(axis=1),
    1.0
)

assert len(model.weights) == 12

print("\nMODEL LOADED SUCCESSFULLY")

for i in range(len(X)):

    print(
        f"\nSample {i + 1}"
    )

    print("Actual:", actual[i])

    print("Prediction:", predictions[i])

    print(
        "Positive probability:",
        round(probabilities[i, 1], 4)
    )

print("\nVQC verification passed.")
