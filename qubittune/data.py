"""Datasets with a seeded train/validation split; the test set stays separate."""
import torch
from torchvision import datasets

DATASETS = {
    "mnist": (datasets.MNIST, (0.1307,), (0.3081,)),
    "fashion": (datasets.FashionMNIST, (0.2860,), (0.3530,)),
    "cifar10": (datasets.CIFAR10, (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
}


def _tensors(name, train):
    cls, mean, std = DATASETS[name]
    ds = cls("data", train=train, download=True)
    x = torch.as_tensor(ds.data).float() / 255
    x = x.unsqueeze(1) if x.ndim == 3 else x.permute(0, 3, 1, 2)
    x = (x - torch.tensor(mean).view(1, -1, 1, 1)) / torch.tensor(std).view(1, -1, 1, 1)
    return x, torch.as_tensor(ds.targets)


def load_data(name, train_samples=5000, val_samples=1000, seed=42):
    x, y = _tensors(name, train=True)
    if train_samples + val_samples > len(y):
        raise ValueError(f"train + validation samples must be at most {len(y)}")
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed))
    train, val = order[:train_samples], order[train_samples:train_samples + val_samples]
    return x[train], y[train], x[val], y[val]


def load_test(name):
    return _tensors(name, train=False)
