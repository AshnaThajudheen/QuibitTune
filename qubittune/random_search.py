"""Random Search baseline for QubitTune."""

import json
import time

import numpy as np

from qubittune.data import load_mnist
from qubittune.evaluate_candidate import evaluate_candidate
from qubittune.search_space import TOTAL_BITS, decode


def run_random_search(
    evaluations=10,
    epochs=1,
    train_samples=800,
    val_samples=200,
    seed=42,
):
    """Run random search using the 16-bit search space."""

    rng = np.random.default_rng(seed)

    x_train, y_train, x_val, y_val = load_mnist(
        train_samples=train_samples,
        val_samples=val_samples,
        seed=seed,
    )

    trials = []

    best_accuracy = -1.0
    best_config = None

    start_time = time.time()

    for evaluation in range(1, evaluations + 1):

        # Generate a random 16-bit chromosome.
        bits = rng.integers(
            0,
            2,
            size=TOTAL_BITS
        ).tolist()

        # Decode the chromosome.
        config = decode(bits)

        # Evaluate the configuration.
        accuracy = evaluate_candidate(
            config,
            x_train,
            y_train,
            x_val,
            y_val,
            epochs=epochs,
            seed=seed + evaluation,
        )

        elapsed = time.time() - start_time

        trial = {
            "evaluation": evaluation,
            "validation_accuracy": accuracy,
            "elapsed_seconds": elapsed,
            "bits": bits,
            "config": config,
        }

        trials.append(trial)

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_config = config

        print(
            f"Evaluation {evaluation}/{evaluations} | "
            f"Validation accuracy: {accuracy:.2%} | "
            f"Best: {best_accuracy:.2%}"
        )

    result = {
        "method": "random_search",
        "seed": seed,
        "evaluations": evaluations,
        "epochs": epochs,
        "train_samples": train_samples,
        "val_samples": val_samples,
        "best_accuracy": best_accuracy,
        "best_config": best_config,
        "elapsed_seconds": time.time() - start_time,
        "trials": trials,
    }

    return result


if __name__ == "__main__":

    result = run_random_search(
        evaluations=10,
        epochs=1,
        train_samples=800,
        val_samples=200,
        seed=42,
    )

    print("\nBest configuration:")
    print(result["best_config"])

    print(
        f"Best validation accuracy: "
        f"{result['best_accuracy']:.2%}"
    )

    with open(
        "random_search_result.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(result, file, indent=2)