"""Kept so older code and tests still work. New code uses trainer.train."""
from .trainer import train


def evaluate_candidate(config, x_train, y_train, x_val, y_val, epochs=1, seed=42, kind="cnn"):
    data = {"x_train": x_train, "y_train": y_train, "x_val": x_val, "y_val": y_val,
            "n_classes": 10}
    return train(kind, config, data, epochs, seed)[1]
