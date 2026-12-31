"""Every neural network except the ConceptNet models. build() picks one."""
import torch
from torch import nn

from .model import MLP, SimpleCNN


class TabularNet(nn.Module):
    """Fully connected network for tables such as UNSW-NB15."""

    def __init__(self, inputs, classes, depth, width, dropout):
        super().__init__()
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(inputs, width), nn.ReLU(), nn.Dropout(dropout)]
            inputs = width
        self.network = nn.Sequential(*layers, nn.Linear(inputs, classes))

    def forward(self, x):
        return self.network(x)


class ConvLSTM(nn.Module):
    """1D-CNN + LSTM. It reads the columns of one row as if they were a sequence."""

    def __init__(self, classes, kernel, layers, hidden, dropout):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 32, kernel, padding=kernel // 2),
                                  nn.ReLU(), nn.MaxPool1d(4))
        self.lstm = nn.LSTM(32, hidden, layers, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, classes))

    def forward(self, x):                       # x: [rows, columns]
        x = self.conv(x.unsqueeze(1))           # [rows, 32, columns / 4]
        states, _ = self.lstm(x.transpose(1, 2))
        return self.out(states[:, -1])          # the last step has seen everything


class ScanCNN(nn.Module):
    """Three convolution blocks for grey MRI images."""

    def __init__(self, classes, kernel, activation, width, dropout):
        super().__init__()
        act = {"relu": nn.ReLU, "gelu": nn.GELU}[activation]
        layers, inputs = [], 1
        for out in (width, 2 * width, 4 * width):
            layers += [nn.Conv2d(inputs, out, kernel, padding=kernel // 2),
                       nn.BatchNorm2d(out), act(), nn.MaxPool2d(2)]
            inputs = out
        self.network = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                                     nn.Dropout(dropout), nn.Linear(inputs * 16, classes))

    def forward(self, x):
        return self.network(x)


class ScanResNet(nn.Module):
    """ResNet-18 that already learned from ImageNet photos (transfer learning)."""

    def __init__(self, classes, trained_part, dropout, pretrained=True):
        super().__init__()
        from torchvision.models import resnet18
        self.net = resnet18(weights="DEFAULT" if pretrained else None)
        self.frozen = trained_part == "last block"
        if self.frozen:
            for name, p in self.net.named_parameters():
                p.requires_grad = name.startswith("layer4")
        self.net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, classes))

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:                         # frozen layers must not drift either
            for name, part in self.net.named_children():
                if name not in ("layer4", "fc"):
                    part.eval()
        return self

    def forward(self, x):
        return self.net(x.expand(-1, 3, -1, -1))   # grey -> three equal colour channels


def build(kind, config, x, classes, pretrained=True):
    """x is a sample of the input; it tells the network its input size."""
    if kind in ("cnn", "mlp"):
        return {"cnn": SimpleCNN, "mlp": MLP}[kind](
            depth=config["depth"], width=config["width"], dropout=config["dropout"],
            channels_in=x.shape[1], size=x.shape[2])
    if kind == "tabular":
        return TabularNet(x.shape[1], classes, config["depth"], config["width"],
                          config["dropout"])
    if kind == "lstm":
        return ConvLSTM(classes, config["kernel"], config["layers"], config["hidden"],
                        config["dropout"])
    if kind == "mri":
        return ScanCNN(classes, config["kernel"], config["activation"], config["width"],
                       config["dropout"])
    if kind == "resnet":
        return ScanResNet(classes, config["trained_part"], config["dropout"], pretrained)
    raise ValueError(f"unknown model kind: {kind}")
