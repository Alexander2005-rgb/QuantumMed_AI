
import numpy as np

from sklearn.svm import SVC

from qiskit_machine_learning.kernels import (
    FidelityStatevectorKernel
)

# Support newer and older Qiskit feature-map APIs
try:
    from qiskit.circuit.library import zz_feature_map

    def create_feature_map(
        num_qubits=4,
        reps=2
    ):
        return zz_feature_map(
            feature_dimension=num_qubits,
            reps=reps,
            entanglement="linear"
        )

except ImportError:
    from qiskit.circuit.library import ZZFeatureMap

    def create_feature_map(
        num_qubits=4,
        reps=2
    ):
        return ZZFeatureMap(
            feature_dimension=num_qubits,
            reps=reps,
            entanglement="linear"
        )


class CardiovascularQSVM:

    def __init__(
        self,
        num_qubits=4,
        reps=2,
        C=1.0,
        seed=42
    ):

        self.num_qubits = num_qubits
        self.reps = reps

        self.feature_map = create_feature_map(
            num_qubits=num_qubits,
            reps=reps
        )

        self.quantum_kernel = (
            FidelityStatevectorKernel(
                feature_map=self.feature_map,
                shots=None,
                enforce_psd=True
            )
        )

        self.classifier = SVC(
            kernel="precomputed",
            C=C,
            probability=True,
            random_state=seed
        )

        self.X_train = None
        self.train_kernel = None

    def compute_kernel(
        self,
        X,
        Y=None
    ):

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError(
                "Expected a two-dimensional array"
            )

        if X.shape[1] != self.num_qubits:
            raise ValueError(
                f"Expected {self.num_qubits} features"
            )

        if not np.isfinite(X).all():
            raise ValueError(
                "Non-finite quantum features"
            )

        return self.quantum_kernel.evaluate(
            x_vec=X,
            y_vec=Y
        )

    def fit(self, X, y):

        self.X_train = np.asarray(
            X,
            dtype=float
        ).copy()

        print("Computing training quantum kernel...")

        self.train_kernel = self.compute_kernel(
            self.X_train
        )

        print(
            "Training kernel shape:",
            self.train_kernel.shape
        )

        print("Training quantum SVM classifier...")

        self.classifier.fit(
            self.train_kernel,
            y
        )

        return self

    def prediction_kernel(self, X):

        if self.X_train is None:
            raise RuntimeError(
                "Model must be trained first"
            )

        return self.compute_kernel(
            X,
            self.X_train
        )

    def predict_proba(self, X):

        kernel_matrix = self.prediction_kernel(X)

        return self.classifier.predict_proba(
            kernel_matrix
        )

    def predict(self, X):

        probabilities = self.predict_proba(X)[:, 1]

        return (
            probabilities >= 0.5
        ).astype(int)


if __name__ == "__main__":

    model = CardiovascularQSVM()

    print("\nQuantum feature map:")

    print(
        model.feature_map.decompose().draw(
            output="text"
        )
    )

    print(
        "\nNumber of qubits:",
        model.feature_map.num_qubits
    )

    print(
        "Number of parameters:",
        model.feature_map.num_parameters
    )

    X = np.array([
        [0.1, 0.2, 0.3, 0.4],
        [0.5, 0.6, 0.7, 0.8]
    ])

    kernel = model.compute_kernel(X)

    print("\nSample quantum kernel:")

    print(kernel)

    print("\nKernel shape:", kernel.shape)

    assert np.allclose(
        np.diag(kernel), 1.0,
        atol=1e-8
    )

    assert np.allclose(
        kernel, kernel.T,
        atol=1e-8
    )

    print("Quantum kernel verification passed.")
