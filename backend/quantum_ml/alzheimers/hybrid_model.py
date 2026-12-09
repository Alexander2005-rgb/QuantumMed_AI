"""Phase 4: end-to-end Alzheimer's hybrid quantum-classical network."""
import sys
from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from backend.ml.alzheimers.classical_dnn import AlzheimersDNN, parameter_count
from backend.quantum_ml.alzheimers.qnn_model import build_quantum_layer


class AlzheimersHybridClassifier(AlzheimersDNN):
    def __init__(self, input_features, num_qubits=4, num_layers=2):
        if num_qubits != 4 or num_layers != 2:
            raise ValueError('This matched experiment requires 4 qubits and 2 layers')
        # Construct the complete DNN first to preserve seeded initialisation
        # of both shared blocks, including the classifier.
        super().__init__(input_features)
        del self.classical_layer
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.quantum_layer = build_quantum_layer(num_qubits, num_layers)

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != self.input_features or not len(x):
            raise ValueError(f'Expected nonempty (batch, {self.input_features}) input')
        if not torch.isfinite(x).all():
            raise ValueError('Non-finite input')
        latent = self.feature_extractor(x)
        quantum_output = self.quantum_layer(torch.pi * latent).to(dtype=latent.dtype)
        if quantum_output.shape != latent.shape:
            raise RuntimeError(f'Unexpected quantum output shape: {quantum_output.shape}')
        return self.classifier(quantum_output).squeeze(-1)


def verify_gradients(model):
    generator = torch.Generator().manual_seed(73)
    x = torch.randn(8, model.input_features, generator=generator).requires_grad_()
    y = torch.tensor([0., 1.] * 4)
    model.train()
    model.zero_grad(set_to_none=True)
    loss = nn.BCEWithLogitsLoss()(model(x), y)
    if not torch.isfinite(loss):
        raise RuntimeError('Non-finite smoke-test loss')
    loss.backward()
    norms = {}
    for name in ['feature_extractor', 'quantum_layer', 'classifier']:
        grads = [p.grad for p in getattr(model, name).parameters() if p.requires_grad]
        if not grads or any(g is None or not torch.isfinite(g).all() for g in grads):
            raise RuntimeError(f'Missing or invalid gradients: {name}')
        norm = float(sum(g.detach().square().sum() for g in grads).sqrt())
        if norm <= 0:
            raise RuntimeError(f'Zero gradient: {name}')
        norms[name] = norm
    if x.grad is None or not torch.isfinite(x.grad).all() or x.grad.norm() <= 0:
        raise RuntimeError('Input gradient failed')
    norms['input'] = float(x.grad.norm())
    model.zero_grad(set_to_none=True)
    return norms


def verify_initialisation(model, seed):
    # Isolate the comparison from the caller's random number state.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        reference = AlzheimersDNN(model.input_features)
    for block in ['feature_extractor', 'classifier']:
        expected = getattr(reference, block).state_dict()
        for key, value in getattr(model, block).state_dict().items():
            torch.testing.assert_close(value, expected[key], rtol=0, atol=0)


def main():
    for dim, expected in [(38, 2021), (28, 1701)]:
        torch.manual_seed(42)
        model = AlzheimersHybridClassifier(dim)
        verify_initialisation(model, 42)
        assert parameter_count(model) == expected
        assert parameter_count(model.quantum_layer) == 24
        print(f'{dim} features | {expected} parameters | gradients: {verify_gradients(model)}')
        x = torch.randn(9, dim)
        p = model.predict_proba(x)
        assert p.shape == (9,) and torch.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        torch.testing.assert_close(p, torch.cat([model.predict_proba(row[None]) for row in x]), atol=1e-6, rtol=1e-5)
        restored = AlzheimersHybridClassifier(dim)
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(restored.predict_proba(x), p)
    print('Both hybrid architectures, matched initialisation, gradients and reload checks passed.')


if __name__ == '__main__':
    main()
