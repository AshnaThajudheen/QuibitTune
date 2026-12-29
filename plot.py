import glob
import matplotlib.pyplot as plt
import pandas as pd

data = pd.concat(pd.read_csv(f) for f in sorted(glob.glob("summary_seed*.csv")))
stats = data.groupby("method")["test_f1"].agg(["mean", "std"])
print(stats.round(4))
stats["mean"].plot.bar(yerr=stats["std"], capsize=5, ylim=(0.8, 0.9))
plt.ylabel("Test macro-F1 (mean ± std, 5 seeds)")
plt.tight_layout()
plt.savefig("comparison.png", dpi=200)