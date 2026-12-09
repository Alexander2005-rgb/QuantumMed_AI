
import torch
import torch.nn as nn


class CardiovascularDNN(nn.Module):

    def __init__(self, input_features=16):

        super().__init__()

        # Classical feature extraction
        self.feature_extractor = nn.Sequential(

            nn.Linear(input_features, 16),
            nn.ReLU(),

            nn.Linear(16, 8),
            nn.ReLU(),

            nn.Linear(8, 4),
            nn.Tanh()
        )

        # Classical middle layer
        # Later replaced by a quantum layer
        self.middle_layer = nn.Sequential(

            nn.Linear(4, 4),
            nn.Tanh()
        )

        # Classification head
        self.classifier = nn.Sequential(

            nn.Linear(4, 8),
            nn.ReLU(),

            nn.Linear(8, 1)
        )

    def forward(self, x):

        features = self.feature_extractor(x)

        features = self.middle_layer(features)

        logits = self.classifier(features)

        return logits.squeeze(-1)


if __name__ == "__main__":

    model = CardiovascularDNN(
        input_features=16
    )

    print(model)

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total_parameters)

    print(
        "Trainable parameters:",
        trainable_parameters
    )

    sample = torch.randn(5, 16)

    output = model(sample)

    probabilities = torch.sigmoid(output)

    print("Input shape:", sample.shape)

    print("Output shape:", output.shape)

    print("Probabilities:", probabilities)
