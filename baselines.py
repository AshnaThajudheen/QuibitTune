"""Metrics plus Grid, Random, TPE and QIEA on UNSW-NB15 (small MLP)
or Brain Tumor MRI (small CNN).

Usage: python baselines.py <folder> [--dataset unsw|mri] [--size 64]
"""
import argparse
import itertools
import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from pipelines import load_mri, load_unsw

GRID = {"lr": [1e-4, 1e-3, 1e-2], "hidden": [64, 128], "dropout": [0.0, 0.3]}


def compute_metrics(y_true, y_pred, n_classes):
    """Accuracy and macro-averaged precision, recall and F1."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(matrix, (y_true, y_pred), 1)
    hits = np.diag(matrix).astype(float)
    precision = hits / np.maximum(matrix.sum(0), 1)
    recall = hits / np.maximum(matrix.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {"accuracy": hits.sum() / len(y_true), "precision": precision.mean(),
            "recall": recall.mean(), "f1": f1.mean()}


BITS = (4, 6, 4)  # learning rate, hidden units, dropout


def decode(bits):
    """14 bits -> a config inside the same ranges the other methods use."""
    values, start = [], 0
    for width in BITS:
        chunk = bits[start:start + width]
        values.append(int("".join(map(str, chunk)), 2) / (2 ** width - 1))
        start += width
    return {"lr": float(10 ** (-4 + 2 * values[0])),
            "hidden": int(round(64 + 64 * values[1])),
            "dropout": float(0.3 * values[2])}


def qiea(run, trials, seed, population=4):
    """Quantum-inspired search: P(bit = 1) = sin^2(theta), rotated toward the best."""
    rng = np.random.default_rng(seed)
    n_bits = sum(BITS)
    theta = np.full((population, n_bits), math.pi / 4)
    best_bits, best_score = None, -1.0
    for _ in range(trials // population):
        observed = (rng.random(theta.shape) < np.sin(theta) ** 2).astype(int)
        for bits in observed:
            score = run(decode(bits.tolist()))
            if score > best_score:
                best_bits, best_score = bits, score
        direction = np.where(best_bits == 1, 1.0, -1.0)
        theta = np.clip(theta + 0.05 * math.pi * direction, 0.1 * math.pi, 0.4 * math.pi)


def run_baseline(method, objective, trials, seed=42):
    """objective(config) returns a dict containing "f1" (validation)."""
    rows = []

    def run(config):
        result = objective(config)
        rows.append({"method": method, "trial": len(rows) + 1, **config, **result})
        print(f"{method} {len(rows)}/{trials}  f1={result['f1']:.4f}", flush=True)
        return result["f1"]

    if method == "grid":
        for values in itertools.product(*GRID.values()):
            run(dict(zip(GRID, values)))
    elif method == "qiea":
        qiea(run, trials, seed)
    elif method == "random":
        rng = np.random.default_rng(seed)
        for _ in range(trials):
            run({"lr": float(10 ** rng.uniform(-4, -2)),
                 "hidden": int(rng.integers(64, 129)),
                 "dropout": float(rng.uniform(0, 0.3))})
    else:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=seed,
                                                                       n_startup_trials=5))
        study.optimize(lambda t: run({
            "lr": t.suggest_float("lr", 1e-4, 1e-2, log=True),
            "hidden": t.suggest_int("hidden", 64, 128),
            "dropout": t.suggest_float("dropout", 0.0, 0.3)}), n_trials=trials)
    return rows


def load_mri_tensors(folder, size, seed):
    """Preload the MRI images as tensors, so trials do not re-read files."""
    mri = load_mri(folder, size=size, seed=seed)
    data = {"class_weights": mri["class_weights"], "kind": "mri"}
    for name in ("train", "val", "test"):
        dataset = mri[name]
        dataset.augment = False
        images = [dataset[i] for i in range(len(dataset))]
        data[f"x_{name}"] = torch.stack([x for x, _ in images])
        data[f"y_{name}"] = torch.tensor([int(y) for _, y in images])
    return data


def build_model(config, data, n_classes):
    if data.get("kind") != "mri":
        return nn.Sequential(
            nn.Linear(data["x_train"].shape[1], config["hidden"]), nn.ReLU(),
            nn.Dropout(config["dropout"]), nn.Linear(config["hidden"], n_classes))
    c = config["hidden"] // 8  # 8 to 16 filters in the first block
    size = data["x_train"].shape[-1] // 8
    blocks = []
    for inputs, outputs in ((1, c), (c, 2 * c), (2 * c, 4 * c)):
        blocks += [nn.Conv2d(inputs, outputs, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
    return nn.Sequential(*blocks, nn.Flatten(), nn.Dropout(config["dropout"]),
                         nn.Linear(4 * c * size * size, n_classes))


def train(config, data, x, y, epochs, seed):
    """Train on the training split and score on (x, y)."""
    torch.manual_seed(seed)
    started = time.perf_counter()
    n_classes = len(data["class_weights"])
    model = build_model(config, data, n_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    loss_fn = nn.CrossEntropyLoss(weight=data["class_weights"])
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(data["y_train"])).split(256):
            optimizer.zero_grad()
            loss_fn(model(data["x_train"][batch]), data["y_train"][batch]).backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        output = torch.cat([model(batch) for batch in x.split(512)])
    return {**compute_metrics(y, output.argmax(1), n_classes),
            "loss": loss_fn(output, y).item(),
            "training_time": time.perf_counter() - started}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--dataset", choices=["unsw", "mri"], default="unsw")
    parser.add_argument("--size", type=int, default=64, help="MRI image size")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.dataset == "mri":
        data = load_mri_tensors(args.folder, args.size, args.seed)
    else:
        data = load_unsw(args.folder, seed=args.seed)
    prefix = "baseline_mri_" if args.dataset == "mri" else "baseline_"
    budget = len(list(itertools.product(*GRID.values())))

    def objective(config):
        return train(config, data, data["x_val"], data["y_val"], args.epochs, args.seed)

    all_rows, summary = [], []
    for method in ("grid", "random", "tpe", "qiea"):
        rows = run_baseline(method, objective, budget, args.seed)
        all_rows += rows
        best = max(rows, key=lambda r: r["f1"])
        # The test set is used only once per method, after the choice is made.
        test = train(best, data, data["x_test"], data["y_test"], args.epochs, args.seed)
        summary.append({"method": method, "trials": len(rows), "val_f1": best["f1"],
                        **{f"test_{k}": test[k]
                           for k in ("accuracy", "precision", "recall", "f1")},
                        "search_seconds": sum(r["training_time"] for r in rows)})
    pd.DataFrame(all_rows).to_csv(f"{prefix}trials.csv", index=False)
    pd.DataFrame(summary).to_csv(f"{prefix}summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))