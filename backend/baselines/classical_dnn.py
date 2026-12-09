
import torch
import torch.nn as nn


class ClassicalDNN(nn.Module):

    def __init__(self, input_features=30):
        super().__init__()

        # Same feature extractor architecture
        # as the hybrid quantum model
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_features, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.Tanh()
        )

        # Classical replacement for quantum layer
        self.middle_layer = nn.Sequential(
            nn.Linear(4, 4),
            nn.Tanh()
        )

        # Same classification head
        self.classifier = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        transformed = self.middle_layer(features)
        logits = self.classifier(transformed)

        return logits.squeeze(-1)


if __name__ == "__main__":
    model = ClassicalDNN()

    print(model)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", parameters)

    sample = torch.randn(2, 30)
    print("Output shape:", model(sample).shape)
