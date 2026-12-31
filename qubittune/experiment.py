"""Run any workloads x methods x seeds. See `python -m qubittune.experiment -h`."""
import argparse
import json
from pathlib import Path

from .adapters import make_adapter
from .search import METHODS, search
from .workloads import WORKLOADS, space_for


def main():
    p = argparse.ArgumentParser(description="QubitTune experiments")
    p.add_argument("--workloads", nargs="+", choices=WORKLOADS, required=True)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=["qea", "random"])
    p.add_argument("--seeds", nargs="+", type=int, default=[1])
    p.add_argument("--population", type=int, default=4)
    p.add_argument("--generations", type=int, default=12)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--train-samples", type=int, default=5000)
    p.add_argument("--val-samples", type=int, default=5000)
    p.add_argument("--final-epochs", type=int, default=0,
                   help="retrain the winner, score the test set and save it (0 = skip)")
    p.add_argument("--out", default="results/runs")
    a = p.parse_args()
    if min(a.population, a.generations, a.epochs, a.train_samples, a.val_samples) < 1:
        p.error("counts must be positive")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    for workload in a.workloads:
        _, widths, decode = space_for(workload)
        for seed in a.seeds:
            adapter = make_adapter(workload, seed, a.train_samples, a.val_samples)
            for method in a.methods:
                # Settings are in the name, so a new run never replaces a different one.
                name = (f"{workload}__{method}__seed{seed}__p{a.population}g{a.generations}"
                        f"e{a.epochs}n{a.train_samples}v{a.val_samples}f{a.final_epochs}")
                path = out / f"{name}.json"
                if path.exists():
                    print(f"{name} is already saved, skipping", flush=True)
                    continue
                print(f"{workload} | {method} | seed {seed}", flush=True)
                result = search(method, adapter.evaluate, a.population, a.generations,
                                seed, a.epochs, widths, decode)
                result.update(workload=workload, settings=vars(a), metric=adapter.metric)
                if a.final_epochs > 0:
                    result.update(adapter.final(result["best_trial"]["config"],
                                                a.final_epochs, Path("models") / name))
                    result["test_score"] = result["test_metrics"][adapter.metric]
                    print(f"  test {adapter.metric}: {result['test_score']:.4f}", flush=True)
                path.write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
