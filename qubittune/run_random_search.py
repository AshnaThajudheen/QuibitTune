"""Run a random-search reference with the same candidate budget as the QIEA demo."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .evaluate_candidate import evaluate_candidate
from .reproducibility import set_seed
from .search_space import TOTAL_BITS, decode


def main():
    parser = argparse.ArgumentParser(description="Run the QubitTune random-search reference")
    parser.add_argument("--evaluations", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-train-samples", type=int, default=5000)
    parser.add_argument("--max-validation-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.evaluations, args.epochs,
           args.max_train_samples, args.max_validation_samples) < 1:
        parser.error("evaluations, epochs, and sample limits must be positive")

    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    trials = []
    best_trial = None
    started = time.perf_counter()
    for evaluation in range(1, args.evaluations + 1):
        # Uniformly sample the same 13-bit encoded search space as QIEA.
        bits = rng.integers(0, 2, size=TOTAL_BITS, dtype=np.uint8)
        config = decode(bits)
        score = evaluate_candidate(
            config, seed=args.seed, epochs=args.epochs,
            max_train_samples=args.max_train_samples,
            max_validation_samples=args.max_validation_samples,
        )
        trial = {
            "evaluation": evaluation,
            "config": config,
            "bits": bits.tolist(),
            **score,
        }
        trials.append(trial)
        if best_trial is None or trial["validation_accuracy"] > best_trial["validation_accuracy"]:
            best_trial = trial
        print(
            f"Evaluation {evaluation}/{args.evaluations} | "
            f"val_accuracy={score['validation_accuracy']:.4f} | config={config}"
        )

    elapsed = time.perf_counter() - started
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    result = {
        "method": "Random Search",
        "seed": args.seed,
        "evaluation_budget": args.evaluations,
        "epochs_per_candidate": args.epochs,
        "max_train_samples": args.max_train_samples,
        "max_validation_samples": args.max_validation_samples,
        "elapsed_seconds": round(elapsed, 2),
        "best_trial": best_trial,
        "trials": trials,
    }
    with (output_dir / "random_search_history.json").open("w", encoding="utf-8") as result_file:
        json.dump(result, result_file, indent=2)
    with (output_dir / "random_search_best_config.json").open("w", encoding="utf-8") as result_file:
        json.dump(best_trial, result_file, indent=2)
    print(f"Saved {len(trials)} candidate evaluations under {output_dir}/")


if __name__ == "__main__":
    main()
