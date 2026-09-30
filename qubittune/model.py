import torch
import torch.nn as nn


class SimpleCNN(nn.Module):

    def __init__(self, depth=2, width=32, dropout=0.0):

        super().__init__()

        # MNIST: 28x28
        # Maximum of 3 pooling operations:
        # 28 -> 14 -> 7 -> 3
        depth = min(depth, 3)

        layers = []

        in_channels = 1
        channels = width

        for _ in range(depth):

            layers.append(
                nn.Conv2d(
                    in_channels,
                    channels,
                    kernel_size=3,
                    padding=1
                )
            )

            layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(2))

            in_channels = channels
            channels *= 2

        self.features = nn.Sequential(*layers)

        # Determine flattened size automatically.
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 28, 28)
            feature_output = self.features(dummy)
            flattened_size = feature_output.view(1, -1).shape[1]

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(flattened_size, 10)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x