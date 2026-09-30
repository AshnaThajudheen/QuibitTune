"""Quantum-Inspired Evolutionary Algorithm for QubitTune."""

import math
import numpy as np

from qubittune.search_space import TOTAL_BITS, decode
from qubittune.evaluate_candidate import evaluate_candidate


def run_qea(
    evaluations=10,
    population_size=4,
    epochs=1,
    train_samples=800,
    val_samples=200,
    seed=42,
):
    rng = np.random.default_rng(seed)

    # Initial Q-bit angles.
    # theta = pi/4 gives P(0) = P(1) = 0.5.
    theta = np.full(
        (population_size, TOTAL_BITS),
        math.pi / 4
    )

    best_bits = None
    best_accuracy = -1.0
    best_config = None

    trials = []
    evaluation = 0

    # Rotation angle.
    delta_theta = 0.05 * math.pi

    # Load the SAME data used by Random Search.
    from qubittune.data import load_mnist

    x_train, y_train, x_val, y_val = load_mnist(
        train_samples=train_samples,
        val_samples=val_samples,
        seed=seed,
    )

    while evaluation < evaluations:

        population_bits = []

        # -------------------------------------------------
        # 1. OBSERVATION
        # -------------------------------------------------

        for individual in range(population_size):

            probabilities = np.sin(theta[individual]) ** 2

            bits = (
                rng.random(TOTAL_BITS) < probabilities
            ).astype(int)

            population_bits.append(bits)

        # -------------------------------------------------
        # 2. EVALUATE EACH OBSERVED SOLUTION
        # -------------------------------------------------

        for individual, bits in enumerate(population_bits):

            if evaluation >= evaluations:
                break

            evaluation += 1

            config = decode(bits.tolist())

            accuracy = evaluate_candidate(
                config,
                x_train,
                y_train,
                x_val,
                y_val,
                epochs=epochs,
                seed=seed + evaluation,
            )

            trials.append({
                "evaluation": evaluation,
                "generation": math.ceil(
                    evaluation / population_size
                ),
                "validation_accuracy": accuracy,
                "bits": bits.tolist(),
                "config": config,
            })

            print(
                f"Evaluation {evaluation}/{evaluations} | "
                f"Validation accuracy: {accuracy:.2%}"
            )

            # -------------------------------------------------
            # 3. UPDATE GLOBAL BEST
            # -------------------------------------------------

            if accuracy > best_accuracy:

                best_accuracy = accuracy
                best_bits = bits.copy()
                best_config = config

                print(
                    f"  New best: {best_accuracy:.2%}"
                )

        # -------------------------------------------------
        # 4. QUANTUM ROTATION UPDATE
        # -------------------------------------------------

        if best_bits is not None:

            for individual in range(population_size):

                for bit in range(TOTAL_BITS):

                    probability = (
                        np.sin(theta[individual, bit]) ** 2
                    )

                    # Move probability toward the best bit.
                    if best_bits[bit] == 1:

                        theta[individual, bit] += delta_theta

                    else:

                        theta[individual, bit] -= delta_theta

                    # Keep angles in a safe range.
                    theta[individual, bit] = np.clip(
                        theta[individual, bit],
                        0.05,
                        math.pi / 2 - 0.05,
                    )

    return {
        "method": "qea",
        "seed": seed,
        "evaluations": evaluation,
        "population_size": population_size,
        "epochs": epochs,
        "best_accuracy": best_accuracy,
        "best_config": best_config,
        "trials": trials,
    }


if __name__ == "__main__":

    result = run_qea(
        evaluations=10,
        population_size=4,
        epochs=1,
        train_samples=800,
        val_samples=200,
        seed=42,
    )

    print("\n==============================")
    print("QIEA RESULT")
    print("==============================")

    print("Best configuration:")
    print(result["best_config"])

    print(
        f"Best validation accuracy: "
        f"{result['best_accuracy']:.2%}"
    )