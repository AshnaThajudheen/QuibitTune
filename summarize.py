"""Tables and graphs for the report. Run: python summarize.py

Reads results/runs/*.json and writes to results/report/. Searches are averaged only
when every setting except the seed is the same.
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent / "results"
KEYS = ("population", "generations", "epochs", "train_samples", "val_samples", "final_epochs")
SHOW = {"qea": "QIEA", "random": "Random", "tpe": "TPE", "grid": "Grid",
        "qea_halving": "QIEA + halving", "random_halving": "Random + halving",
        "qea_adaptive": "QIEA, adaptive turn", "qea_own": "QIEA, own best"}


def mean_sd(values):
    if any(v is None for v in values):
        return "not tested"
    sd = np.std(values, ddof=1) if len(values) > 1 else float("nan")
    return f"{np.mean(values):.4f}" + ("" if sd != sd else f" ± {sd:.4f}")


def main():
    groups = defaultdict(lambda: defaultdict(dict))
    for path in sorted((ROOT / "runs").glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        setting = tuple(r["settings"][k] for k in KEYS)
        groups[r["workload"], setting][r["method"]][r["seed"]] = r
    out = ROOT / "report"
    out.mkdir(exist_ok=True)
    rows = []
    for (workload, setting), methods in groups.items():
        tag = workload + "_" + "-".join(map(str, setting))
        fig, ax = plt.subplots(figsize=(7, 4))
        for method, by_seed in methods.items():
            runs = list(by_seed.values())
            validation = {s: r["best_trial"]["validation_accuracy"] for s, r in by_seed.items()}
            p = ""
            if method != "qea" and "qea" in methods:
                both = sorted(set(by_seed) & set(methods["qea"]))
                qea = [methods["qea"][s]["best_trial"]["validation_accuracy"] for s in both]
                other = [validation[s] for s in both]
                if len(both) >= 5 and qea != other:
                    p = f"{wilcoxon(qea, other).pvalue:.3f}"
            rows.append({
                "Workload": workload, "Settings": "-".join(map(str, setting)),
                "Method": SHOW.get(method, method), "Seeds": len(runs),
                "Metric": runs[0].get("metric", "accuracy"),
                "Best validation": mean_sd(list(validation.values())),
                "Test": mean_sd([r.get("test_score", r.get("test_accuracy")) for r in runs]),
                "Epochs trained": round(np.mean([r["training_epochs"] for r in runs])),
                "Minutes": round(np.mean([r["elapsed_seconds"] for r in runs]) / 60, 1),
                "p against QIEA": p})
            # Best score against epochs spent, so halving is compared fairly.
            if method in ("qea_adaptive", "qea_own"):
                continue
            curves, end = [], max(r["training_epochs"] for r in runs)
            for r in runs:
                spent, best, line = 0, np.nan, np.full(end + 1, np.nan)
                longest = max(t["epochs"] for t in r["trials"])
                for t in r["trials"]:
                    spent += t["epochs"]
                    if t["epochs"] == longest:
                        best = np.nanmax([best, t["validation_accuracy"]])
                    line[spent:] = best
                curves.append(line)
            curves = np.array(curves)
            ready = ~np.isnan(curves).any(0)
            x = np.arange(end + 1)[ready]
            ax.step(x, curves[:, ready].mean(0), where="post", label=SHOW.get(method, method))
        ax.set(xlabel="Epochs trained in total", title=workload,
               ylabel=f"Best validation {runs[0].get('metric', 'accuracy')} (mean of seeds)")
        ax.legend()
        fig.savefig(out / f"{tag}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
