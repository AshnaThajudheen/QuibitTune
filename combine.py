import glob
import pandas as pd

frames = [pd.read_csv(f).assign(seed=i+1) for i , f in enumerate(sorted(glob.glob("summary_seed*.csv")))]

data=pd.concat(frames)
columns=["val_f1","test_accuracy","test_precision","test_recall","test_f1","search_seconds"]
mean,std=data.groupby("method")[columns].mean(), data.groupby("method")[columns].std()
table=mean.round(4).astype(str)
print(table.T.to_string())
table.to_csv("baseline_comparison.csv")
