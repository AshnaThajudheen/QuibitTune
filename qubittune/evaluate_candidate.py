"""Train one CNN configuration and return validation accuracy."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from qubittune.model import SimpleCNN


def evaluate_candidate(
    config,
    x_train,
    y_train,
    x_val,
    y_val,
    epochs=1,
    seed=42,
):
    """Train one configuration and return its validation accuracy."""

    torch.manual_seed(seed)

    model = SimpleCNN(
        depth=config["depth"],
        width=config["width"],
        dropout=config["dropout"],
    )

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

            optimizer.zero_grad()

            outputs = model(images)

            loss = nn.functional.cross_entropy(
                outputs,
                labels,
            )

            loss.backward()

            optimizer.step()

    model.eval()

    with torch.no_grad():

        outputs = model(x_val)

        predictions = outputs.argmax(dim=1)

        accuracy = (
            predictions == y_val
        ).float().mean().item()

    return accuracy