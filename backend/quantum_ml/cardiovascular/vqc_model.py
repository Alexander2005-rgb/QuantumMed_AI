
import numpy as np
import joblib

from importlib.metadata import version

from qiskit.primitives import StatevectorSampler

from qiskit_machine_learning.algorithms import VQC

from qiskit_machine_learning.optimizers import COBYLA


# Support older and newer feature-map APIs.

try:
    from qiskit.circuit.library import (
        zz_feature_map,
        real_amplitudes
    )

except ImportError:

    from qiskit.circuit.library import (
        ZZFeatureMap as zz_feature_map,
        RealAmplitudes as real_amplitudes
    )


# ========================================
# 1. PARITY MAPPING
# ========================================

def parity(bitstring):

    return int(bitstring).bit_count() % 2


# ========================================
# 2. CARDIOVASCULAR VQC
# ========================================

class CardiovascularVQC:

    def __init__(
        self,
        num_qubits=4,
        feature_reps=2,
        ansatz_reps=2,
        maxiter=100,
        shots=1024,
        seed=42
    ):

        self.num_qubits = num_qubits
        self.feature_reps = feature_reps
        self.ansatz_reps = ansatz_reps
        self.maxiter = maxiter
        self.shots = shots
        self.seed = seed

        self.history = []
        self.weights = None

        self.model = self.build_model(
            training=True
        )


    # ====================================
    # 3. BUILD QUANTUM MODEL
    # ====================================

    def build_model(self, training=False):

        feature_map = zz_feature_map(
            self.num_qubits,
            reps=self.feature_reps,
            entanglement="linear"
        )

        ansatz = real_amplitudes(
            self.num_qubits,
            reps=self.ansatz_reps,
            entanglement="linear"
        )

        rng = np.random.default_rng(
            self.seed
        )

        initial_point = rng.uniform(
            -0.1,
            0.1,
            size=ansatz.num_parameters
        )

        sampler = StatevectorSampler(
            default_shots=self.shots,
            seed=(
                self.seed if training
                else self.seed + 1
            )
        )

        optimizer = COBYLA(
            maxiter=self.maxiter
        )

        return VQC(

            feature_map=feature_map,

            ansatz=ansatz,

            optimizer=optimizer,

            sampler=sampler,

            loss="cross_entropy",

            interpret=parity,

            output_shape=2,

            initial_point=initial_point,

            callback=(
                self.callback
                if training else None
            )
        )


    # ====================================
    # 4. TRAINING CALLBACK
    # ====================================

    def callback(self, weights, loss):

        evaluation = len(self.history) + 1

        self.history.append({

            "evaluation": evaluation,

            "loss": float(loss)
        })

        print(
            f"Evaluation {evaluation} | "
            f"Loss: {float(loss):.6f}",
            flush=True
        )


    # ====================================
    # 5. INPUT VALIDATION
    # ====================================

    def validate_input(self, X):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:

            raise ValueError(
                "Input must be a 2D array"
            )

        if X.shape[1] != self.num_qubits:

            raise ValueError(
                f"Expected {self.num_qubits} features"
            )

        if not np.isfinite(X).all():

            raise ValueError(
                "Non-finite input values"
            )

        if (
            np.any(X < -1e-8)
            or np.any(X > np.pi + 1e-8)
        ):

            raise ValueError(
                "Quantum features must be in [0, pi]"
            )

        return X


    # ====================================
    # 6. TRAIN MODEL
    # ====================================

    def fit(self, X, y):

        X = self.validate_input(X)

        y = np.asarray(y)

        if y.shape != (len(X),):

            raise ValueError(
                "Input and label shape mismatch"
            )

        if set(np.unique(y)) != {0, 1}:

            raise ValueError(
                "Both binary classes are required"
            )

        self.history = []

        self.model = self.build_model(
            training=True
        )

        print("\nStarting VQC optimisation...")

        self.model.fit(
            X,
            y.astype(int)
        )

        self.weights = np.asarray(
            self.model.weights,
            dtype=float
        ).copy()

        if not np.isfinite(self.weights).all():

            raise RuntimeError(
                "Invalid trained quantum weights"
            )

        print("\nVQC training completed.")

        return self


    # ====================================
    # 7. PREDICT CLASS PROBABILITIES
    # ====================================

    def predict_proba(self, X):

        if self.weights is None:

            raise RuntimeError(
                "Train or load the model first"
            )

        X = self.validate_input(X)

        # A fresh inference sampler keeps evaluation
        # independent of the training sampler state.

        inference_model = self.build_model(
            training=False
        )

        probabilities = (
            inference_model.neural_network.forward(
                X,
                self.weights
            )
        )

        probabilities = np.asarray(
            probabilities,
            dtype=float
        )

        if probabilities.shape != (len(X), 2):

            raise ValueError(
                "Unexpected VQC output shape"
            )

        if not np.isfinite(probabilities).all():

            raise ValueError(
                "Invalid probability values"
            )

        if (
            np.any(probabilities < -1e-8)
            or np.any(probabilities > 1 + 1e-8)
            or not np.allclose(
                probabilities.sum(axis=1),
                1.0,
                atol=1e-6
            )
        ):

            raise ValueError(
                "Invalid probability distribution"
            )

        return probabilities


    def predict(self, X, threshold=0.5):

        probabilities = self.predict_proba(X)

        return (
            probabilities[:, 1] >= threshold
        ).astype(int)


    # ====================================
    # 8. SAVE TRAINED WEIGHTS
    # ====================================

    def save(self, path):

        if self.weights is None:

            raise RuntimeError(
                "Model has not been trained"
            )

        bundle = {

            "model_name": "cardiovascular_vqc",

            "weights": self.weights,

            "num_qubits": self.num_qubits,

            "feature_reps": self.feature_reps,

            "ansatz_reps": self.ansatz_reps,

            "maxiter": self.maxiter,

            "shots": self.shots,

            "seed": self.seed,

            "feature_columns": [
                f"q_feature_{i}"
                for i in range(self.num_qubits)
            ],

            "qiskit_version": version("qiskit"),

            "qml_version": version(
                "qiskit-machine-learning"
            ),

            "threshold": 0.5,

            "research_only": True
        }

        joblib.dump(bundle, path)


    # ====================================
    # 9. LOAD TRAINED WEIGHTS
    # ====================================

    @classmethod
    def load(cls, path):

        bundle = joblib.load(path)

        if (
            bundle["qiskit_version"]
            != version("qiskit")
            or bundle["qml_version"]
            != version("qiskit-machine-learning")
        ):

            raise RuntimeError(
                "Qiskit version mismatch. "
                "Use the training environment."
            )

        instance = cls(

            num_qubits=bundle["num_qubits"],

            feature_reps=bundle["feature_reps"],

            ansatz_reps=bundle["ansatz_reps"],

            maxiter=bundle["maxiter"],

            shots=bundle["shots"],

            seed=bundle["seed"]
        )

        instance.weights = np.asarray(
            bundle["weights"],
            dtype=float
        )

        if instance.weights.shape != (
            instance.model.ansatz.num_parameters,
        ):

            raise ValueError(
                "Checkpoint weight shape mismatch"
            )

        return instance


# ========================================
# 10. MODEL ARCHITECTURE TEST
# ========================================

if __name__ == "__main__":

    model = CardiovascularVQC()

    print("\nFeature Map:")

    print(
        model.model.feature_map.decompose().draw(
            output="text"
        )
    )

    print("\nVariational Ansatz:")

    print(
        model.model.ansatz.decompose().draw(
            output="text"
        )
    )

    print(
        "\nQubits:",
        model.num_qubits
    )

    print(
        "Input parameters:",
        model.model.feature_map.num_parameters
    )

    print(
        "Trainable quantum parameters:",
        model.model.ansatz.num_parameters
    )

    assert model.model.ansatz.num_parameters == 12

    print("VQC architecture verification passed.")
