"""Hybrid Quantum-Classical 3D MRI Classifier (Phase 9).

Architecture:
  3D Conv3DBackbone -> 4D latent projection (tanh * pi)
  -> PennyLane 4-qubit AngleEmbedding + StronglyEntanglingLayers
  -> PauliZ expectation readout -> Linear head
"""

from __future__ import annotations

import pennylane as qml
import torch
import torch.nn as nn

from backend.research.alzheimers_mri.classical_cnn import Conv3DBackbone


def build_quantum_layer(n_qubits: int = 4, n_layers: int = 2) -> qml.qnn.TorchLayer:
    """Create a PennyLane TorchLayer with AngleEmbedding and StronglyEntanglingLayers."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch")
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    weight_shapes = {"weights": (n_layers, n_qubits, 3)}
    return qml.qnn.TorchLayer(circuit, weight_shapes)


class HybridQuantumMRI3DCNN(nn.Module):
    """Hybrid 3D CNN + 4-qubit variational quantum circuit classifier."""

    def __init__(self, in_channels: int = 1, n_qubits: int = 4, n_layers: int = 2):
        super().__init__()
        self.n_qubits = n_qubits
        self.backbone = Conv3DBackbone(in_channels=in_channels, latent_dim=32)
        self.to_quantum = nn.Linear(32, n_qubits)
        self.quantum_layer = build_quantum_layer(n_qubits=n_qubits, n_layers=n_layers)
        self.readout = nn.Linear(n_qubits, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        angles = torch.tanh(self.to_quantum(features)) * torch.pi
        q_out = self.quantum_layer(angles)
        return self.readout(q_out).squeeze(-1)
