
import torch
import torch.nn as nn
import pennylane as qml


NUM_QUBITS = 4
NUM_LAYERS = 2


def create_quantum_layer(
    num_qubits=NUM_QUBITS,
    num_layers=NUM_LAYERS
):
    device = qml.device(
        "default.qubit",
        wires=num_qubits,
        shots=None
    )

    @qml.qnode(
        device,
        interface="torch",
        diff_method="best"
    )
    def quantum_circuit(inputs, weights):

        # Encode the PCA features
        qml.AngleEmbedding(
            features=inputs,
            wires=range(num_qubits),
            rotation="Y"
        )

        # Trainable rotations and entanglement
        qml.StronglyEntanglingLayers(
            weights=weights,
            wires=range(num_qubits)
        )

        # One measurement per qubit
        return [
            qml.expval(qml.PauliZ(i))
            for i in range(num_qubits)
        ]

    weight_shapes = {
        "weights": qml.StronglyEntanglingLayers.shape(
            n_layers=num_layers,
            n_wires=num_qubits
        )
    }

    return qml.qnn.TorchLayer(
        quantum_circuit,
        weight_shapes
    )


class HybridQNN(nn.Module):

    def __init__(
        self,
        num_qubits=NUM_QUBITS,
        num_layers=NUM_LAYERS
    ):
        super().__init__()

        self.quantum_layer = create_quantum_layer(
            num_qubits=num_qubits,
            num_layers=num_layers
        )

        # Convert quantum measurements
        # into one binary classification logit
        self.classifier = nn.Linear(
            num_qubits,
            1
        )

    def forward(self, x):

        quantum_features = self.quantum_layer(x)

        # Output logits; sigmoid is applied
        # only when probabilities are needed.
        logits = self.classifier(
            quantum_features
        )

        return logits.squeeze(-1)
