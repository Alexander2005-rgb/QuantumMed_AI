
import torch
from hybrid_model import HybridQuantumClassifier

model = HybridQuantumClassifier()

X = torch.randn(2, 30)
y = torch.tensor([0.0, 1.0])

logits = model(X)
loss = torch.nn.BCEWithLogitsLoss()(logits, y)

loss.backward()

for name, parameter in model.named_parameters():
    if "quantum_layer" in name:
        print(
            name,
            "Gradient available:",
            parameter.grad is not None
        )
