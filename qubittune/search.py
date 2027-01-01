"""One search loop for every method. Each workload brings its own bit layout."""
import itertools
import time

import numpy as np

from .qea import QubitPopulation
from .search_space import BIT_WIDTHS, decode as decode_image

METHODS = ("qea", "random", "tpe", "grid", "qea_halving", "random_halving",
           "qea_adaptive", "qea_own")
# qea_adaptive: the turn shrinks over time. qea_own: each individual follows its own
# best. Both are for the ablation study.


def trials_per_generation(method, population):
    """Halving trains 4 configurations, then the best 2, then the best 1."""
    total = population
    while method.endswith("_halving") and population > 1:
        population //= 2
        total += population
    return total


def grid_points(widths, count):
    """Evenly spaced points of a coarse grid: 4 values for the learning rate,
    lowest and highest for everything else."""
    levels = [(2, 6, 10, 14) if w == 4 else (0, 2 ** w - 1) for w in widths]
    points = list(itertools.product(*levels))
    if count > len(points):
        raise ValueError(f"grid has {len(points)} points, fewer than {count} trials")
    chosen = [points[i] for i in np.linspace(0, len(points) - 1, count).astype(int)]
    return [to_bits(codes, widths) for codes in chosen]


def to_bits(codes, widths):
    return [int(b) for c, w in zip(codes, widths) for b in format(c, f"0{w}b")]


def search(method, evaluate, population=4, generations=3, seed=42, epochs=1,
           widths=BIT_WIDTHS, decode=decode_image):
    """evaluate(config, epochs) returns a validation score from 0 to 1 (higher is
    better), or {"score": ..., "history": ...}. Saved as "validation_accuracy",
    whatever the metric is.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    n_bits = sum(widths)
    rng = np.random.default_rng(seed)
    uses_qea = method.startswith("qea")
    if uses_qea:
        qubits = QubitPopulation(n_bits, population, seed, generations,
                                 own_best=method == "qea_own",
                                 adaptive=method == "qea_adaptive")
        angles = [qubits.theta.tolist()]
    if method == "grid":
        grid = grid_points(widths, population * generations)
    if method == "tpe":
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    trials, seen, best, started = [], set(), None, time.perf_counter()

    def run(bits, generation, budget):
        trial = {"evaluation": len(trials) + 1, "generation": generation,
                 "epochs": budget, "bits": bits, "config": decode(bits)}
        try:
            result = evaluate(trial["config"], budget)
            if not isinstance(result, dict):
                result = {"score": result}
        except Exception as error:              # for example: out of GPU memory
            result = {"score": 0.0}
            trial["error"] = f"{type(error).__name__}: {error}"
            if len(trials) >= 2 and all("error" in t for t in trials):
                raise                           # everything fails: a bug, so stop
        trial["validation_accuracy"] = float(result["score"])
        trial["history"] = result.get("history", [])
        trial["elapsed_seconds"] = time.perf_counter() - started
        trials.append(trial)
        seen.add(tuple(bits))
        print(f"  trial {trial['evaluation']} (gen {generation}, {budget} ep): "
              f"{trial['validation_accuracy']:.4f} {trial.get('error', '')}".rstrip(), flush=True)
        return trial

    def score(trial):
        return trial["validation_accuracy"]

    for generation in range(1, generations + 1):
        if uses_qea:
            batch = qubits.observe(seen)
        elif method == "grid":
            batch = grid[(generation - 1) * population:generation * population]
        elif method == "tpe":
            batch = [None] * population
        else:
            batch = []
            while len(batch) < population:
                bits = rng.integers(0, 2, n_bits).tolist()
                if tuple(bits) not in seen and bits not in batch:
                    batch.append(bits)

        screened = []
        for bits in batch:
            if method == "tpe":
                asked = study.ask()
                bits = to_bits([asked.suggest_int(f"p{i}", 0, 2 ** w - 1)
                                for i, w in enumerate(widths)], widths)
            screened.append(run(bits, generation, epochs))
            if method == "tpe":
                study.tell(asked, score(screened[-1]))

        # Successive Halving: keep the better half and double its epochs.
        group, budget = screened, epochs
        while method.endswith("_halving") and len(group) > 1:
            group = sorted(group, key=score, reverse=True)[:len(group) // 2]
            budget *= 2
            group = [run(t["bits"], generation, budget) for t in group]

        leader = max(group, key=score)          # compared only at equal epochs
        if best is None or score(leader) > score(best):
            best = leader
        if uses_qea:
            qubits.learn([t["bits"] for t in screened], [score(t) for t in screened],
                         best["bits"])
            angles.append(qubits.theta.tolist())

    return {"method": method, "seed": seed, "evaluations": len(trials),
            "training_epochs": sum(t["epochs"] for t in trials),
            "elapsed_seconds": time.perf_counter() - started,
            "angles": angles if uses_qea else None,
            "best_trial": best, "trials": trials}
