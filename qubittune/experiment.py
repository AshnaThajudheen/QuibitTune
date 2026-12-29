"""Run any workloads x methods x seeds. See `python -m qubittune.experiment -h`."""
import argparse
import json
from pathlib import Path

from .data import load_data, load_test
from .evaluate_candidate import evaluate_candidate
from .search import METHODS, search

WORKLOADS = {
    "mnist-mlp": ("mnist", "mlp"),
    "mnist-cnn": ("mnist", "cnn"),
    "fashion-cnn": ("fashion", "cnn"),
    "cifar10-cnn": ("cifar10", "cnn"),
}


def main():
    p = argparse.ArgumentParser(description="QubitTune experiments")
    p.add_argument("--workloads", nargs="+", choices=WORKLOADS, default=list(WORKLOADS))
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--population", type=int, default=4)
    p.add_argument("--generations", type=int, default=3)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--train-samples", type=int, default=5000)
    p.add_argument("--val-samples", type=int, default=1000)
    p.add_argument("--final-epochs", type=int, default=0,
                   help="retrain the winner and score the test set (0 = skip)")
    p.add_argument("--out", default="results/runs")
    a = p.parse_args()
    if min(a.population, a.generations, a.epochs, a.train_samples, a.val_samples) < 1:
        p.error("counts must be positive")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for workload in a.workloads:
        dataset, kind = WORKLOADS[workload]
        for seed in a.seeds:
            data = load_data(dataset, a.train_samples, a.val_samples, seed)
            for method in a.methods:
                print(f"{workload} | {method} | seed {seed}", flush=True)

                def evaluate(config, epochs):
                    return evaluate_candidate(config, *data, epochs=epochs,
                                              seed=seed, kind=kind)

                result = search(method, evaluate, a.population, a.generations,
                                seed, a.epochs)
                result.update(workload=workload, settings=vars(a))
                if a.final_epochs > 0:
                    full = load_data(dataset, 50000, 10000, seed)
                    _, result["test_accuracy"] = evaluate_candidate(
                        result["best_trial"]["config"], *full, epochs=a.final_epochs,
                        seed=seed, kind=kind, test=load_test(dataset))
                    print(f"  test accuracy: {result['test_accuracy']:.4f}")
                path = out / f"{workload}__{method}__seed{seed}.json"
                path.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
