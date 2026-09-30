"""Run the initial QIEA loop with a fixed, explicit model-evaluation budget."""
import argparse
import json
import time
from pathlib import Path

from .evaluate_candidate import evaluate_candidate
from .qea import QubitPopulation
from .reproducibility import set_seed
from .search_space import TOTAL_BITS, decode


def main():
    parser = argparse.ArgumentParser(description="Run QubitTune's initial QIEA search")
    parser.add_argument("--population", type=int, default=4)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-train-samples", type=int, default=5000)
    parser.add_argument("--max-validation-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.population, args.generations, args.epochs,
           args.max_train_samples, args.max_validation_samples) < 1:
        parser.error("population, generations, epochs, and sample limits must be positive")

    set_seed(args.seed)
    qbits = QubitPopulation(TOTAL_BITS, seed=args.seed)
    trials = []
    best_trial = None
    started = time.perf_counter()
    evaluation_number = 0
    for generation in range(1, args.generations + 1):
        observations = qbits.observe(args.population)
        for candidate_index, bits in enumerate(observations, start=1):
            evaluation_number += 1
            config = decode(bits)
            score = evaluate_candidate(
                config, seed=args.seed, epochs=args.epochs,
                max_train_samples=args.max_train_samples,
                max_validation_samples=args.max_validation_samples,
            )
            trial = {
                "evaluation": evaluation_number,
                "generation": generation,
                "candidate": candidate_index,
                "bits": bits.tolist(),
                "config": config,
                **score,
            }
            trials.append(trial)
            if best_trial is None or trial["validation_accuracy"] > best_trial["validation_accuracy"]:
                best_trial = trial
            print(
                f"Generation {generation}/{args.generations} "
                f"candidate {candidate_index}/{args.population} | "
                f"val_accuracy={score['validation_accuracy']:.4f} | config={config}"
            )
        # Rotate the probability representation toward the best observed string.
        qbits.rotate_toward(best_trial["bits"])
        print(f"Best so far: {best_trial['validation_accuracy']:.4f}")

    elapsed = time.perf_counter() - started
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)
    result = {
        "method": "QIEA prototype",
        "seed": args.seed,
        "population": args.population,
        "generations": args.generations,
        "evaluation_budget": args.population * args.generations,
        "epochs_per_candidate": args.epochs,
        "max_train_samples": args.max_train_samples,
        "max_validation_samples": args.max_validation_samples,
        "elapsed_seconds": round(elapsed, 2),
        "best_trial": best_trial,
        "trials": trials,
    }
    with (output_dir / "qea_history.json").open("w", encoding="utf-8") as result_file:
        json.dump(result, result_file, indent=2)
    with (output_dir / "qea_best_config.json").open("w", encoding="utf-8") as result_file:
        json.dump(best_trial, result_file, indent=2)
    print(f"Saved {len(trials)} candidate evaluations under {output_dir}/")


if __name__ == "__main__":
    main()
