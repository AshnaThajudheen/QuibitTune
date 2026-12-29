"""Train one CNN configuration and return validation accuracy."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from qubittune.model import MLP, SimpleCNN
from qubittune.reproducibility import get_device, set_seed


def evaluate_candidate(
    config,
    x_train,
    y_train,
    x_val,
    y_val,
    epochs=1,
    seed=42,
    kind="cnn",
    test=None,
):
    """Train one configuration and return its validation accuracy."""

    set_seed(seed)
    device = get_device()

    model = {"cnn": SimpleCNN, "mlp": MLP}[kind](
        depth=config["depth"],
        width=config["width"],
        dropout=config["dropout"],
        channels_in=x_train.shape[1],
        size=x_train.shape[2],
    ).to(device)

    if config["optimizer"] == "Adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )

    elif config["optimizer"] == "SGD":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config["learning_rate"],
            momentum=0.9,
            weight_decay=config["weight_decay"],
        )

    elif config["optimizer"] == "RMSprop":
        optimizer = torch.optim.RMSprop(
            model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )

    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )

    train_dataset = TensorDataset(x_train, y_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
    )

    for _ in range(epochs):

        model.train()

        for images, labels in train_loader:

            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = nn.functional.cross_entropy(
                outputs,
                labels,
            )

            loss.backward()

            optimizer.step()

    model.eval()

    def accuracy(x, y):
        correct = 0
        with torch.no_grad():
            for images, labels in zip(x.split(512), y.split(512)):
                predictions = model(images.to(device)).argmax(dim=1)
                correct += (predictions.cpu() == labels).sum().item()
        return correct / len(y)

    # With `test`, also score the held-out set (final model only).
    if test is not None:
        return accuracy(x_val, y_val), accuracy(*test)

    return accuracy(x_val, y_val)
