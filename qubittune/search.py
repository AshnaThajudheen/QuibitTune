"""One search loop for every method, over the same 16-bit space."""
import time

import numpy as np

from .qea import QubitPopulation
from .search_space import BIT_WIDTHS, TOTAL_BITS, decode

METHODS = ("qea", "qea_staged", "random", "tpe")


def search(method, evaluate, population=4, generations=3, seed=42, epochs=1):
    """`evaluate(config, epochs)` returns validation accuracy.

    qea_staged screens each generation at `epochs`, then retrains the top half
    at 3x `epochs`; its winner is chosen from those longer runs only.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    qubits = QubitPopulation(TOTAL_BITS, population, seed)
    rng = np.random.default_rng(seed)
    if method == "tpe":
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    trials, best, started = [], None, time.perf_counter()

    def run(bits, generation, budget):
        config = decode(bits)
        trial = {"evaluation": len(trials) + 1, "generation": generation,
                 "epochs": budget, "bits": bits, "config": config,
                 "validation_accuracy": evaluate(config, budget),
                 "elapsed_seconds": time.perf_counter() - started}
        trials.append(trial)
        print(f"  trial {trial['evaluation']} (gen {generation}, {budget} ep): "
              f"{trial['validation_accuracy']:.4f}", flush=True)
        return trial

    for generation in range(1, generations + 1):
        if method.startswith("qea"):
            batch = qubits.observe().tolist()
        elif method == "random":
            batch = rng.integers(0, 2, size=(population, TOTAL_BITS)).tolist()
        else:
            batch = [None] * population

        done = []
        for bits in batch:
            if method == "tpe":
                asked = study.ask()
                bits = [int(b) for i, width in enumerate(BIT_WIDTHS)
                        for b in format(asked.suggest_int(f"p{i}", 0, 2 ** width - 1),
                                        f"0{width}b")]
            done.append(run(bits, generation, epochs))
            if method == "tpe":
                study.tell(asked, done[-1]["validation_accuracy"])

        if method == "qea_staged":
            done.sort(key=lambda t: t["validation_accuracy"], reverse=True)
            done = [run(t["bits"], generation, 3 * epochs)
                    for t in done[:max(1, population // 2)]]

        leader = max(done, key=lambda t: t["validation_accuracy"])
        if best is None or leader["validation_accuracy"] > best["validation_accuracy"]:
            best = leader
        if method.startswith("qea"):
            qubits.rotate_toward(best["bits"])

    return {"method": method, "seed": seed, "evaluations": len(trials),
            "training_epochs": sum(t["epochs"] for t in trials),
            "elapsed_seconds": time.perf_counter() - started,
            "best_trial": best, "trials": trials}
