"""Leakage-aware pipelines for Brain Tumor MRI and UNSW-NB15.

Usage: python pipelines.py unsw <folder with the 2 CSVs>
       python pipelines.py mri  <folder with Training/ and Testing/>
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

CATEGORICAL = ["proto", "service", "state"]


def stratified_split(labels, val_fraction=0.15, seed=42):
    rng = np.random.default_rng(seed)
    train, val = [], []
    for c in np.unique(labels):
        index = rng.permutation(np.flatnonzero(labels == c))
        n = int(round(len(index) * val_fraction))
        val.extend(index[:n])
        train.extend(index[n:])
    return rng.permutation(train), rng.permutation(val)


def class_weights(y, n_classes):
    """Balanced weights for CrossEntropyLoss, from training labels only."""
    counts = np.bincount(y, minlength=n_classes)
    return torch.tensor(len(y) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)


def load_unsw(folder, target="label", val_fraction=0.15, seed=42):
    """target: "label" (normal/attack) or "attack_cat" (10 classes)."""
    frames = [pd.read_csv(p) for p in Path(folder).glob("*.csv")]
    if len(frames) != 2:
        raise ValueError("expected exactly two CSV files")
    # The official training set is the larger one (some downloads swap the names).
    test, train = sorted(frames, key=len)
    features = [c for c in train.columns if c not in ("id", "label", "attack_cat")]
    missing = set(features + [target]) - set(test.columns)
    if missing:
        raise ValueError(f"test CSV is missing columns: {sorted(missing)}")

    original = len(train)
    train = train.drop_duplicates(subset=features)
    unique = len(train)
    seen = pd.MultiIndex.from_frame(test[features])
    train = train[~pd.MultiIndex.from_frame(train[features]).isin(seen)]

    classes = sorted(train[target].unique())
    encode = {c: i for i, c in enumerate(classes)}
    y_all = train[target].map(encode).to_numpy()
    fit_index, val_index = stratified_split(y_all, val_fraction, seed)
    fit = train.iloc[fit_index]

    numeric = [c for c in features if c not in CATEGORICAL]
    categories = {c: sorted(fit[c].unique()) for c in CATEGORICAL}
    # log1p tames heavy-tailed counts and rates.
    logged = np.log1p(fit[numeric].clip(lower=0))
    mean, std = logged.mean(), logged.std().replace(0, 1)

    def transform(frame):
        parts = [((np.log1p(frame[numeric].clip(lower=0)) - mean) / std).to_numpy()]
        for column, values in categories.items():
            codes = pd.Index(values).get_indexer(frame[column])
            # Values unseen in training become an all-zero row.
            parts.append(np.vstack([np.eye(len(values)), np.zeros(len(values))])[codes])
        return torch.tensor(np.hstack(parts), dtype=torch.float32)

    data = {}
    for name, frame in (("train", fit), ("val", train.iloc[val_index]), ("test", test)):
        data[f"x_{name}"] = transform(frame)
        data[f"y_{name}"] = torch.tensor(frame[target].map(encode).to_numpy())
    data["class_weights"] = class_weights(data["y_train"].numpy(), len(classes))
    data["metadata"] = {
        "classes": [str(c) for c in classes],
        "input_features": data["x_train"].shape[1],
        "rows": {n: len(data[f"y_{n}"]) for n in ("train", "val", "test")},
        "removed_duplicate_training_rows": original - unique,
        "removed_training_rows_found_in_test": unique - len(train),
    }
    return data


class MRIDataset(Dataset):
    def __init__(self, paths, labels, size, augment=False):
        self.paths, self.labels, self.size, self.augment = paths, labels, size, augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = Image.open(self.paths[i]).convert("L").resize((self.size, self.size))
        x = torch.from_numpy(np.array(image, dtype=np.float32) / 255).unsqueeze(0)
        if self.augment and torch.rand(1) < 0.5:
            x = x.flip(-1)
        return (x - 0.5) / 0.5, self.labels[i]


def load_mri(folder, size=224, val_fraction=0.15, seed=42, keep_augmented=False):
    """Returns datasets for DataLoader. Files with "-aug-" are dropped by default."""
    root = Path(folder)
    seen, removed = set(), {"augmented": 0, "duplicates": 0}
    items = {"Testing": [], "Training": []}
    classes = sorted(p.name for p in (root / "Training").iterdir() if p.is_dir())
    # Testing goes first, so a shared image is removed from Training.
    for split in items:
        for label, name in enumerate(classes):
            for path in sorted((root / split / name).glob("*.jpg")):
                if "-aug-" in path.name and not keep_augmented:
                    removed["augmented"] += 1
                    continue
                with Image.open(path) as image:
                    key = hashlib.md5(str(image.size).encode()
                                      + image.convert("L").tobytes()).hexdigest()
                if key in seen:
                    removed["duplicates"] += 1
                    continue
                seen.add(key)
                items[split].append((path, label))

    labels = np.array([label for _, label in items["Training"]])
    fit_index, val_index = stratified_split(labels, val_fraction, seed)

    def dataset(rows, augment=False):
        return MRIDataset([p for p, _ in rows], [y for _, y in rows], size, augment)

    data = {"train": dataset([items["Training"][i] for i in fit_index], True),
            "val": dataset([items["Training"][i] for i in val_index]),
            "test": dataset(items["Testing"])}
    data["class_weights"] = class_weights(labels[fit_index], len(classes))
    data["metadata"] = {
        "classes": classes,
        "images": {n: len(data[n]) for n in ("train", "val", "test")},
        "removed": removed,
    }
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check a dataset and print its report")
    parser.add_argument("dataset", choices=["unsw", "mri"])
    parser.add_argument("folder")
    args = parser.parse_args()
    result = (load_unsw if args.dataset == "unsw" else load_mri)(args.folder)
    report = dict(result["metadata"], class_weights=result["class_weights"].tolist())
    print(json.dumps(report, indent=2))
