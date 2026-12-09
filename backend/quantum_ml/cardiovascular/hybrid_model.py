
import torch
import torch.nn as nn

from qnn_model import build_quantum_layer


class CardiovascularHybridClassifier(nn.Module):

    def __init__(
        self,
        input_features=16,
        num_qubits=4,
        num_layers=2
    ):

        super().__init__()

        self.input_features = input_features
        self.num_qubits = num_qubits
        self.num_layers = num_layers

        # ====================================
        # 1. CLASSICAL FEATURE EXTRACTOR
        # ====================================

        self.feature_extractor = nn.Sequential(

            nn.Linear(input_features, 16),
            nn.ReLU(),

            nn.Linear(16, 8),
            nn.ReLU(),

            nn.Linear(8, num_qubits),
            nn.Tanh()
        )

        # ====================================
        # 2. QUANTUM PROCESSING LAYER
        # ====================================

        self.quantum_layer = build_quantum_layer(

            num_qubits=num_qubits,

            num_layers=num_layers
        )

        # ====================================
        # 3. CLASSICAL CLASSIFICATION HEAD
        # ====================================

        self.classifier = nn.Sequential(

            nn.Linear(num_qubits, 8),

            nn.ReLU(),

            nn.Linear(8, 1)
        )


    # ========================================
    # 4. FORWARD PROPAGATION
    # ========================================

    def forward(self, x):

        if x.ndim != 2:

            raise ValueError(
                "Expected a two-dimensional input"
            )

        if x.shape[1] != self.input_features:

            raise ValueError(
                f"Expected {self.input_features} features"
            )

        # Classical representation
        features = self.feature_extractor(x)

        # Tanh output is between -1 and +1.
        # Map latent features to rotation angles.
        quantum_angles = torch.pi * features

        # Differentiable quantum circuit
        quantum_output = self.quantum_layer(
            quantum_angles
        )

        quantum_output = quantum_output.to(
            dtype=self.classifier[0].weight.dtype
        )

        # Classical classification
        logits = self.classifier(
            quantum_output
        )

        return logits.squeeze(-1)


    # ========================================
    # 5. PROBABILITY PREDICTION
    # ========================================

    def predict_proba(self, x):

        self.eval()

        with torch.no_grad():

            logits = self.forward(x)

            return torch.sigmoid(logits)


# ============================================
# 6. ARCHITECTURE AND GRADIENT TEST
# ============================================

if __name__ == "__main__":

    torch.manual_seed(42)

    model = CardiovascularHybridClassifier()

    print("\nHybrid Quantum-Classical Model:")
    print(model)

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    quantum_parameters = sum(
        p.numel()
        for p in model.quantum_layer.parameters()
        if p.requires_grad
    )

    classical_parameters = (
        total_parameters - quantum_parameters
    )

    print("\nClassical parameters:",
          classical_parameters)

    print("Quantum parameters:",
          quantum_parameters)

    print("Total parameters:",
          total_parameters)

    # Simulated preprocessed input
    X = torch.randn(8, 16)

    labels = torch.randint(
        0, 2, (8,)
    ).float()

    logits = model(X)

    loss = nn.BCEWithLogitsLoss()(
        logits,
        labels
    )

    loss.backward()

    # Verify end-to-end gradient propagation.
    for name, parameter in model.named_parameters():

        assert parameter.grad is not None, name

        assert torch.isfinite(
            parameter.grad
        ).all(), name

    assert (
        model.quantum_layer.weights.grad
        .abs().sum().item() > 0
    )

    assert (
        model.feature_extractor[0].weight.grad
        .abs().sum().item() > 0
    )

    assert total_parameters == 517

    assert logits.shape == (8,)

    print("\nInput shape:", X.shape)

    print("Output shape:", logits.shape)

    print(
        "Probabilities:",
        torch.sigmoid(logits.detach())
    )

    print("\nClassical gradient test passed.")

    print("Quantum gradient test passed.")

    print("Hybrid architecture verified.")
