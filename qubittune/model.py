import torch
import torch.nn as nn


class SimpleCNN(nn.Module):

    def __init__(self, depth=2, width=32, dropout=0.0, channels_in=1, size=28):

        super().__init__()

        # MNIST is 28x28, so only the first 3 blocks pool
        # (28 -> 14 -> 7 -> 3). Deeper blocks keep the size.
        layers = []

        in_channels = channels_in
        channels = width

        for block in range(depth):

            layers.append(
                nn.Conv2d(
                    in_channels,
                    channels,
                    kernel_size=3,
                    padding=1
                )
            )

            layers.append(nn.ReLU())
            if block < 3:
                layers.append(nn.MaxPool2d(2))

            in_channels = channels
            channels = min(channels * 2, 256)

        self.features = nn.Sequential(*layers)

        # Determine flattened size automatically.
        with torch.no_grad():
            dummy = torch.zeros(1, channels_in, size, size)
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

class MLP(nn.Module):
    """Fully connected network; hidden size is width * 8 (64 to 512)."""

    def __init__(self, depth=2, width=32, dropout=0.0, channels_in=1, size=28):
        super().__init__()
        layers, inputs = [nn.Flatten()], channels_in * size * size
        for _ in range(depth):
            layers += [nn.Linear(inputs, width * 8), nn.ReLU(), nn.Dropout(dropout)]
            inputs = width * 8
        layers.append(nn.Linear(inputs, 10))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)
