"""Dataset loading and reproducible train/validation splitting."""

import torch
from torchvision import datasets, transforms


def load_mnist(train_samples=800, val_samples=200, seed=42):
    """Load a fixed MNIST train/validation subset."""

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    dataset = datasets.MNIST(
        "data",
        train=True,
        download=True,
        transform=transform
    )

    generator = torch.Generator().manual_seed(seed)

    indices = torch.randperm(
        len(dataset),
        generator=generator
    ).tolist()

    train_indices = indices[:train_samples]

    val_indices = indices[
        train_samples:train_samples + val_samples
    ]

    x_train = torch.stack([
        dataset[i][0] for i in train_indices
    ])

    y_train = torch.tensor([
        dataset[i][1] for i in train_indices
    ])

    x_val = torch.stack([
        dataset[i][0] for i in val_indices
    ])

    y_val = torch.tensor([
        dataset[i][1] for i in val_indices
    ])

    return x_train, y_train, x_val, y_val