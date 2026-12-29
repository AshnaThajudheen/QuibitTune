import io
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from qubittune.experiment import WORKLOADS
from qubittune.search import METHODS

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "results" / "runs"


COLUMNS = ["val_f1", "test_accuracy", "test_precision", "test_recall", "test_f1"]


def baseline_section():
    """UNSW-NB15 and Brain Tumor MRI results written by baselines.py."""
    st.header("UNSW-NB15 and Brain Tumor MRI baselines")
    st.caption("Put one summary CSV per seed in results/baselines/unsw or "
               "results/baselines/mri, or upload them here.")
    for name, folder in (("UNSW-NB15", "unsw"), ("Brain Tumor MRI", "mri")):
        st.subheader(name)
        files = sorted((ROOT / "results" / "baselines" / folder).glob("*.csv"))
        sources = [(f.name, f.read_bytes()) for f in files]
        sources += [(u.name, u.getvalue()) for u in st.file_uploader(
            f"{name} summary CSVs", type="csv", accept_multiple_files=True,
            key=folder) or []]
        frames = []
        for label, content in sources:
            frame = pd.read_csv(io.BytesIO(content))
            if "method" in frame and "test_f1" in frame:
                frames.append(frame.assign(source=label))
        if not frames:
            st.info("No results yet.")
            continue
        data = pd.concat(frames)
        unique = len({f.drop(columns="source").to_csv() for f in frames})
        if unique < len(frames):
            st.warning("Some files contain identical results, probably the same run "
                       "copied more than once. Only distinct runs are counted.")
            frames = list({f.drop(columns="source").to_csv(): f for f in frames}.values())
            data = pd.concat(frames)
        grouped = data.groupby("method")[COLUMNS]
        table = grouped.mean().round(4).astype(str)
        if len(frames) > 1:
            table += " ± " + grouped.std().round(4).astype(str)
        st.caption(f"{len(frames)} distinct run(s)")
        st.dataframe(table)
        st.bar_chart(grouped.mean()["test_f1"])

st.set_page_config(page_title="QubitTune", layout="wide")
st.title("QubitTune")
st.caption("Quantum-inspired (classical) hyperparameter optimization")

with st.sidebar:
    workloads = st.multiselect("Workloads", list(WORKLOADS), ["mnist-cnn"])
    methods = st.multiselect("Methods", METHODS, ["qea", "random"])
    seeds = st.text_input("Seeds (space separated)", "42")
    population = st.number_input("Population", 2, 20, 4)
    generations = st.number_input("Generations", 1, 50, 3)
    epochs = st.number_input("Epochs per trial", 1, 20, 1)
    train = st.number_input("Training samples", 500, 50000, 5000, 500)
    val = st.number_input("Validation samples", 200, 10000, 1000, 200)
    final = st.number_input("Final test epochs (0 = skip)", 0, 50, 0)
    start = st.button("Run experiment", type="primary")

if start:
    if not (workloads and methods and seeds.split()):
        st.error("Choose at least one workload, method and seed.")
    else:
        command = [sys.executable, "-u", "-m", "qubittune.experiment",
                   "--workloads", *workloads, "--methods", *methods,
                   "--seeds", *seeds.split(), "--population", str(population),
                   "--generations", str(generations), "--epochs", str(epochs),
                   "--train-samples", str(train), "--val-samples", str(val),
                   "--final-epochs", str(final)]
        box, log = st.empty(), []
        with st.spinner("Running. Keep this tab open."):
            process = subprocess.Popen(command, cwd=ROOT, text=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            for line in process.stdout:
                log.append(line.rstrip())
                box.code("\n".join(log[-15:]))
        if process.wait():
            st.error("The run failed. See the log above.")
        else:
            st.success("Finished.")

runs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(RUNS.glob("*.json"))]
if not runs:
    st.info("No results yet. Choose settings and run an experiment.")
    baseline_section()
    st.stop()

# Only runs with identical search settings are averaged together.
keys = ("population", "generations", "epochs", "train_samples", "val_samples")
table = pd.DataFrame([{
    "workload": r["workload"], "method": r["method"], "seed": r["seed"],
    "settings": "/".join(str(r["settings"][k]) for k in keys),
    "validation": r["best_trial"]["validation_accuracy"],
    "test": r.get("test_accuracy"), "epochs used": r["training_epochs"],
    "seconds": r["elapsed_seconds"]} for r in runs])

st.subheader("Comparison (mean over seeds)")
st.caption("settings = population/generations/epochs/train/validation")
summary = table.groupby(["workload", "settings", "method"]).agg(
    seeds=("seed", "count"), validation=("validation", "mean"),
    std=("validation", "std"), test=("test", "mean"),
    epochs_used=("epochs used", "mean"), seconds=("seconds", "mean"))
st.dataframe(summary.reset_index(), hide_index=True)

st.subheader("Single run")
index = st.selectbox("Run", range(len(runs)), format_func=lambda i: (
    f"{runs[i]['workload']} · {runs[i]['method']} · seed {runs[i]['seed']}"))
run = runs[index]
trials = pd.DataFrame([{"trial": t["evaluation"], "epochs": t["epochs"],
                        "accuracy": t["validation_accuracy"], **t["config"]}
                       for t in run["trials"]])
st.line_chart(trials.set_index("trial")["accuracy"])
st.json(run["best_trial"]["config"])
st.dataframe(trials, hide_index=True)
st.download_button("Download all results (CSV)", table.to_csv(index=False), "qubittune.csv")

baseline_section()