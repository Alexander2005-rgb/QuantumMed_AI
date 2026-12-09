"""QuantumMed AI – Alzheimer's classical neural network baseline."""
import torch
from torch import nn


class AlzheimersDNN(nn.Module):
    def __init__(self, input_features: int):
        super().__init__()
        self.input_features = input_features
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_features, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 8), nn.ReLU(),
            nn.Linear(8, 4), nn.Tanh(),
        )
        self.classical_layer = nn.Sequential(nn.Linear(4, 4), nn.Tanh())
        self.classifier = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != self.input_features:
            raise ValueError(f'Expected (batch, {self.input_features}) input')
        return self.classifier(self.classical_layer(self.feature_extractor(x))).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x):
        self.eval()
        return torch.sigmoid(self(x))


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    torch.manual_seed(42)
    for dimension, expected in [(38, 2017), (28, 1697)]:
        model = AlzheimersDNN(dimension)
        x = torch.randn(8, dimension)
        y = torch.tensor([0., 1.] * 4)
        logits = model(x)
        assert logits.shape == (8,)
        loss = nn.BCEWithLogitsLoss()(logits, y)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert model.feature_extractor[0].weight.grad.abs().sum() > 0
        assert parameter_count(model) == expected
        p = model.predict_proba(x)
        assert torch.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        print(f'{dimension} inputs | {expected} parameters | forward/backward PASS')
