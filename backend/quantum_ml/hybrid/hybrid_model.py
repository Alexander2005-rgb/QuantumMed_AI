
import torch
import torch.nn as nn
import pennylane as qml


NUM_INPUT_FEATURES = 30
NUM_QUBITS = 4
NUM_QUANTUM_LAYERS = 2


def build_quantum_layer(num_qubits, num_layers):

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
    def circuit(inputs, weights):

        qml.AngleEmbedding(
            inputs,
            wires=range(num_qubits),
            rotation="Y"
        )

        qml.StronglyEntanglingLayers(
            weights,
            wires=range(num_qubits)
        )

        return [
            qml.expval(qml.PauliZ(wire))
            for wire in range(num_qubits)
        ]

    weight_shapes = {
        "weights": qml.StronglyEntanglingLayers.shape(
            n_layers=num_layers,
            n_wires=num_qubits
        )
    }

    return qml.qnn.TorchLayer(
        circuit,
        weight_shapes
    )


class HybridQuantumClassifier(nn.Module):

    def __init__(
        self,
        input_features=NUM_INPUT_FEATURES,
        num_qubits=NUM_QUBITS,
        quantum_layers=NUM_QUANTUM_LAYERS
    ):
        super().__init__()

        # Classical feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_features, 16),
            nn.ReLU(),

            nn.Linear(16, 8),
            nn.ReLU(),

            nn.Linear(8, num_qubits),
            nn.Tanh()
        )

        # Quantum circuit
        self.quantum_layer = build_quantum_layer(
            num_qubits,
            quantum_layers
        )

        # Classical classification head
        self.classifier = nn.Sequential(
            nn.Linear(num_qubits, 8),
            nn.ReLU(),

            nn.Linear(8, 1)
        )

    def forward(self, x):

        # Extract trainable features
        features = self.feature_extractor(x)

        # Restrict angles to [-pi, pi]
        angles = torch.pi * features

        # Quantum transformation
        quantum_output = self.quantum_layer(angles)

        # Binary classification logit
        logits = self.classifier(quantum_output)

        return logits.squeeze(-1)
