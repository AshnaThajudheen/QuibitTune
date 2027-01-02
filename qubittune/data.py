"""Datasets with a seeded train/validation split; the test set stays separate."""
from functools import lru_cache
from pathlib import Path

import numpy as np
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



CLASS_NAMES = {
    "fashion": ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt",
                "Sneaker", "Bag", "Ankle boot"],
    "cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse",
                "ship", "truck"],
}


@lru_cache(maxsize=1)
def _load_files(dataset, seed, image_size):
    """UNSW-NB15, MRI or an uploaded CSV, already cleaned and split."""
    if dataset == "unsw":
        from pipelines import load_unsw
        data = load_unsw("data/UNSW-NB15", seed=seed)
        data["classes"] = ["normal", "attack"]
    elif dataset == "mri":
        from baselines import load_mri_tensors
        data = load_mri_tensors("data/BRAIN_TUMOR_MRI", image_size, seed)
        data["classes"] = sorted(p.name for p in Path("data/BRAIN_TUMOR_MRI/Training").iterdir()
                                 if p.is_dir())
    else:
        import pandas as pd
        from pipelines import class_weights
        from .tabular import prepare
        target = Path("data/custom/target.txt").read_text(encoding="utf-8")
        data = prepare(pd.read_csv("data/custom/dataset.csv"), target, seed)
        data["class_weights"] = class_weights(data["y_train"], len(data["classes"]))
        data = {k: torch.as_tensor(v) if isinstance(v, np.ndarray) else v
                for k, v in data.items()}
    data["n_classes"] = len(data["classes"])
    return data


def load_workload(dataset, kind, train_samples, val_samples, seed, final=False):
    """One dictionary with x_ and y_ for train, val and (when final) test.

    Searches use the first train_samples and val_samples rows to save time.
    The final run uses everything.
    """
    if dataset in DATASETS:
        if final:
                        train_samples, val_samples = (40000 if dataset == "cifar10" else 50000), 10000
        parts = load_data(dataset, train_samples, val_samples, seed)
        data = dict(zip(("x_train", "y_train", "x_val", "y_val"), parts))
        data["classes"] = CLASS_NAMES.get(dataset, [str(i) for i in range(10)])
        data["n_classes"] = 10
        if final:
            data["x_test"], data["y_test"] = load_test(dataset)
        return data
    data = dict(_load_files(dataset, seed, 128 if kind == "resnet" else 64))
    if not final:
        for part, count in (("train", train_samples), ("val", val_samples)):
            order = torch.randperm(len(data[f"y_{part}"]),
                                   generator=torch.Generator().manual_seed(seed))[:count]
            data[f"x_{part}"] = data[f"x_{part}"][order]
            data[f"y_{part}"] = data[f"y_{part}"][order]
    return data
