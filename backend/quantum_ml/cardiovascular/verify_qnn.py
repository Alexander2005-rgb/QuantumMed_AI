
from pathlib import Path

import numpy as np
import pandas as pd
import pennylane as qml
import torch

from qnn_model import CardiovascularQNN


ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = (

    ROOT / "artifacts"

    / "cardiovascular"

    / "quantum_models"

    / "cardiovascular_qnn_best.pth"
)

DATA_PATH = (

    ROOT / "research"

    / "results"

    / "cardiovascular"

    / "qsvm"

    / "quantum_validation_subset.csv"
)


# Load saved checkpoint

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


# Reconstruct model

model = CardiovascularQNN(

    num_qubits=checkpoint["num_qubits"],

    num_layers=checkpoint["num_layers"]
)

model.load_state_dict(

    checkpoint["model_state_dict"]
)

model.eval()


# Load validation samples

df = pd.read_csv(DATA_PATH)

features = checkpoint["feature_columns"]

X = torch.tensor(

    df[features].head(5).to_numpy(),

    dtype=torch.float32
)

actual = df["cardio"].head(5).to_numpy()


# Generate predictions

probabilities = model.predict_proba(X)

probabilities = probabilities.numpy()

predicted = (

    probabilities >=
    checkpoint["classification_threshold"]

).astype(int)


# Validate predictions

assert probabilities.shape == (5,)

assert np.isfinite(probabilities).all()

assert np.all(
    (probabilities >= 0)
    & (probabilities <= 1)
)

assert sum(
    p.numel()
    for p in model.parameters()
) == 29


# Check saved validation predictions

saved = pd.read_csv(

    ROOT / "research" / "results"

    / "cardiovascular" / "qnn"

    / "validation_predictions.csv"
)

expected = saved.set_index(
    "source_row_index",
    verify_integrity=True
).loc[df["source_row_index"].head(5)]

assert np.array_equal(
    expected["actual"].to_numpy(),
    actual
)

assert np.allclose(

    probabilities,

    expected["positive_probability"].to_numpy(),

    atol=1e-5
)


print("\nQNN MODEL LOADED SUCCESSFULLY")

print(
    "Best epoch:",
    checkpoint["best_epoch"]
)

for i in range(len(X)):

    print(f"\nSample {i + 1}")

    print("Actual:", actual[i])

    print("Prediction:", predicted[i])

    print(

        "Positive probability:",

        round(float(probabilities[i]), 4)
    )

print("\nSaved prediction consistency passed.")

print("QNN verification passed.")
