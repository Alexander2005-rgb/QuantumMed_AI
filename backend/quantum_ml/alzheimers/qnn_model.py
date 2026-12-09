"""Phase 3.3: reusable differentiable PennyLane layer and Alzheimer's QNN."""
import torch
from torch import nn


def build_quantum_layer(num_qubits=4, num_layers=2):
    """Reusable in Phase 4; accepts batched angles (including signed angles)."""
    import pennylane as qml
    if num_qubits < 2 or num_layers < 1:
        raise ValueError('Invalid circuit dimensions')
    wires = list(range(num_qubits))
    dev = qml.device('default.qubit', wires=wires, shots=None)

    @qml.qnode(dev, interface='torch', diff_method='backprop')
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=wires, rotation='Y')
        qml.StronglyEntanglingLayers(weights, wires=wires)
        return [qml.expval(qml.PauliZ(i)) for i in wires]

    layer = qml.qnn.TorchLayer(circuit, {'weights': (num_layers, num_qubits, 3)})
    with torch.no_grad():
        nn.init.uniform_(layer.weights, -0.1, 0.1)
    return layer


class AlzheimersQNN(nn.Module):
    def __init__(self, num_qubits=4, num_layers=2):
        super().__init__()
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.quantum_layer = build_quantum_layer(num_qubits, num_layers)
        self.classifier = nn.Linear(num_qubits, 1)

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != self.num_qubits or len(x) == 0:
            raise ValueError('Expected nonempty batched quantum features')
        if not torch.isfinite(x).all() or (x < -1e-6).any() or (x > torch.pi + 1e-6).any():
            raise ValueError('QNN expects finite angles in [0, pi]')
        z = self.quantum_layer(x).to(dtype=self.classifier.weight.dtype)
        if z.shape != x.shape:
            raise RuntimeError(f'Unexpected quantum output shape: {z.shape}')
        return self.classifier(z).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x):
        self.eval()
        return torch.sigmoid(self(x))


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def verify_gradients(model):
    """Check both trainable blocks and differentiability with respect to inputs."""
    generator = torch.Generator().manual_seed(73)
    x = (torch.rand(8, model.num_qubits, generator=generator) * torch.pi).requires_grad_()
    y = torch.tensor([0., 1.] * 4)
    model.train()
    model.zero_grad(set_to_none=True)
    loss = nn.BCEWithLogitsLoss()(model(x), y)
    if not torch.isfinite(loss):
        raise RuntimeError('Non-finite smoke-test loss')
    loss.backward()
    norms = {}
    for name, block in [('quantum', model.quantum_layer), ('classifier', model.classifier)]:
        grads = [p.grad for p in block.parameters() if p.requires_grad]
        if not grads or any(g is None or not torch.isfinite(g).all() for g in grads):
            raise RuntimeError(f'Invalid {name} gradients')
        norms[name] = float(sum(g.detach().square().sum() for g in grads).sqrt())
        if norms[name] <= 0:
            raise RuntimeError(f'Zero {name} gradient norm')
    if x.grad is None or not torch.isfinite(x.grad).all() or x.grad.norm() <= 0:
        raise RuntimeError('Input gradient check failed')
    norms['input'] = float(x.grad.norm())
    model.zero_grad(set_to_none=True)
    return norms


def main():
    import pennylane as qml
    torch.manual_seed(42)
    model = AlzheimersQNN()
    assert parameter_count(model.quantum_layer) == 24
    assert parameter_count(model) == 29
    print(qml.draw(model.quantum_layer.qnode)(torch.zeros(4), model.quantum_layer.weights))
    print('Gradient norms:', verify_gradients(model))
    x = torch.rand(9, 4) * torch.pi
    p = model.predict_proba(x)
    assert p.shape == (9,) and torch.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    torch.testing.assert_close(p, torch.cat([model.predict_proba(x[i:i+1]) for i in range(len(x))]), atol=1e-6, rtol=1e-5)
    restored = AlzheimersQNN()
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored.predict_proba(x), p)
    print('24 quantum + 5 classical = 29 trainable parameters')
    print('Forward, backward, input gradient and state reload checks passed.')

if __name__ == '__main__':
    main()
