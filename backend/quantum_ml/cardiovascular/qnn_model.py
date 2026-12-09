
import pennylane as qml
import torch
import torch.nn as nn


# ========================================
# 1. QUANTUM LAYER
# ========================================

def build_quantum_layer(
    num_qubits=4,
    num_layers=2
):

    device = qml.device(
        "default.qubit",
        wires=num_qubits,
        shots=None
    )

    wires = list(range(num_qubits))

    @qml.qnode(
        device,
        interface="torch",
        diff_method="backprop"
    )
    def quantum_circuit(inputs, weights):

        # Encode classical features
        qml.AngleEmbedding(
            inputs,
            wires=wires,
            rotation="Y"
        )

        # Trainable quantum circuit
        qml.StronglyEntanglingLayers(
            weights,
            wires=wires
        )

        # Quantum measurements
        return [
            qml.expval(qml.PauliZ(i))
            for i in wires
        ]

    weight_shapes = {
        "weights": (
            num_layers,
            num_qubits,
            3
        )
    }

    quantum_layer = qml.qnn.TorchLayer(
        quantum_circuit,
        weight_shapes
    )

    # Initialise quantum weights
    with torch.no_grad():

        nn.init.uniform_(
            quantum_layer.weights,
            a=-0.1,
            b=0.1
        )

    return quantum_layer


# ========================================
# 2. CARDIOVASCULAR QNN
# ========================================

class CardiovascularQNN(nn.Module):

    def __init__(
        self,
        num_qubits=4,
        num_layers=2
    ):

        super().__init__()

        self.num_qubits = num_qubits
        self.num_layers = num_layers

        self.quantum_layer = (
            build_quantum_layer(
                num_qubits=num_qubits,
                num_layers=num_layers
            )
        )

        # Classical output head
        self.classifier = nn.Linear(
            num_qubits,
            1
        )


    def forward(self, x):

        if x.ndim != 2:

            raise ValueError(
                "Expected input shape "
                "[batch_size, num_qubits]"
            )

        if x.shape[1] != self.num_qubits:

            raise ValueError(
                f"Expected {self.num_qubits} features"
            )

        # Input features already scaled to [0, pi].
        # Do not multiply them by pi again.
        quantum_output = self.quantum_layer(x)

        quantum_output = quantum_output.to(
            dtype=self.classifier.weight.dtype
        )

        logits = self.classifier(
            quantum_output
        )

        return logits.squeeze(-1)


    def predict_proba(self, x):

        self.eval()

        with torch.no_grad():

            logits = self.forward(x)

            return torch.sigmoid(logits)


# ========================================
# 3. MODEL ARCHITECTURE TEST
# ========================================

if __name__ == "__main__":

    torch.manual_seed(42)

    model = CardiovascularQNN(
        num_qubits=4,
        num_layers=2
    )

    print("\nQuantum Neural Network:")
    print(model)

    quantum_parameters = sum(
        p.numel()
        for p in model.quantum_layer.parameters()
        if p.requires_grad
    )

    classical_parameters = sum(
        p.numel()
        for p in model.classifier.parameters()
        if p.requires_grad
    )

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        "\nQuantum parameters:",
        quantum_parameters
    )

    print(
        "Classical parameters:",
        classical_parameters
    )

    print(
        "Total parameters:",
        total_parameters
    )

    X = torch.rand(5, 4) * torch.pi

    logits = model(X)

    probabilities = torch.sigmoid(
        logits
    )

    print("\nInput shape:", X.shape)

    print("Output shape:", logits.shape)

    print("Probabilities:", probabilities)

    # Verify quantum gradients
    loss = logits.mean()

    loss.backward()

    gradient = model.quantum_layer.weights.grad

    assert gradient is not None

    assert torch.isfinite(gradient).all()

    assert gradient.abs().sum().item() > 0

    assert logits.shape == (5,)

    assert total_parameters == 29

    print("\nQuantum gradient test passed.")

    print("QNN architecture verified.")
