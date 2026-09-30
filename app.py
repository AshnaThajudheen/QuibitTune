import json
import subprocess
import sys
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parent
RESULT_FILE = ROOT / "results" / "baseline.json"
QEA_RESULT_FILE = ROOT / "results" / "qea_history.json"
RANDOM_RESULT_FILE = ROOT / "results" / "random_search_history.json"

st.set_page_config(page_title="QubitTune Model-Aware HPO Prototype", page_icon="🧠", layout="wide")
st.title("QubitTune")
st.caption("Quantum-inspired hyperparameter optimization across deep-learning workloads")

st.info(
    "Current prototype: one reproducible MNIST CNN workload with initial QIEA and Random Search pilots. "
    "The target framework adds model adapters and staged training budgets across MLP/CNN workloads on MNIST, Fashion-MNIST, and CIFAR-10. "
    "Cross-model experiments, resource scheduling, and repeated-seed studies are planned. "
    "This is a classical method; no quantum advantage is claimed."
)

with st.sidebar:
    st.header("Baseline settings")
    epochs = st.slider("Training epochs", min_value=1, max_value=10, value=3)
    seed = st.number_input("Random seed", min_value=0, max_value=99999, value=42)
    batch_size = st.selectbox("Batch size", [64, 128, 256], index=1)
    learning_rate = st.select_slider(
        "Learning rate", options=[0.0001, 0.0005, 0.001, 0.005], value=0.001
    )
    dropout = st.select_slider("Dropout", options=[0.1, 0.25, 0.4, 0.5], value=0.25)
    run_clicked = st.button("Train baseline", type="primary", width="stretch")
    st.divider()
    st.header("QIEA prototype")
    st.caption("12 candidate evaluations · 1 epoch each · fixed 5,000/1,000 example subset")
    run_qea_clicked = st.button("Run QIEA prototype", width="stretch")
    run_random_clicked = st.button("Run Random Search reference", width="stretch")

if run_clicked:
    command = [
        sys.executable, "-m", "qubittune.train_baseline",
        "--epochs", str(epochs), "--seed", str(seed),
        "--batch-size", str(batch_size),
        "--learning-rate", str(learning_rate), "--dropout", str(dropout),
    ]
    with st.spinner("Training the CNN. The first run also downloads MNIST…"):
        completed = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, check=False
        )
    if completed.stdout:
        st.code(completed.stdout, language="text")
    if completed.returncode != 0:
        st.error("Training did not finish. Details:")
        st.code(completed.stderr or "No additional error text was returned.")
    else:
        st.success("Baseline training finished. Results are saved in results/baseline.json.")

if run_qea_clicked:
    command = [
        sys.executable, "-m", "qubittune.run_qea",
        "--population", "4", "--generations", "3", "--epochs", "1",
        "--max-train-samples", "5000", "--max-validation-samples", "1000",
        "--seed", str(seed),
    ]
    with st.spinner(
        "Running 12 candidate CNN evaluations. Each candidate uses 5,000 "
        "training and 1,000 validation examples…"
    ):
        completed = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, check=False
        )
    if completed.stdout:
        st.code(completed.stdout, language="text")
    if completed.returncode != 0:
        st.error("The QIEA run did not finish. Details:")
        st.code(completed.stderr or "No additional error text was returned.")
    else:
        st.success("QIEA prototype finished. Candidate records are saved in results/qea_history.json.")

if run_random_clicked:
    command = [
        sys.executable, "-m", "qubittune.run_random_search",
        "--evaluations", "12", "--epochs", "1",
        "--max-train-samples", "5000", "--max-validation-samples", "1000",
        "--seed", str(seed),
    ]
    with st.spinner(
        "Running 12 Random Search CNN evaluations with the same data subset "
        "and training budget as QIEA…"
    ):
        completed = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, check=False
        )
    if completed.stdout:
        st.code(completed.stdout, language="text")
    if completed.returncode != 0:
        st.error("Random Search did not finish. Details:")
        st.code(completed.stderr or "No additional error text was returned.")
    else:
        st.success(
            "Random Search finished. Candidate records are saved in "
            "results/random_search_history.json."
        )

st.subheader("Prototype benchmark: MNIST CNN")
if not RESULT_FILE.exists():
    st.write("No baseline run is saved yet. Choose settings on the left and select **Train baseline**.")
else:
    with RESULT_FILE.open(encoding="utf-8") as result_file:
        result = json.load(result_file)

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Best validation accuracy", f"{result['best_validation_accuracy']:.2%}")
    metric2.metric("Training time", f"{result['elapsed_seconds']:.1f} sec")
    metric3.metric("Compute device", result["device"])

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("**Validation accuracy across epochs**")
        history = result.get("history", [])
        if history:
            accuracy_values = [row["validation_accuracy"] for row in history]
            st.metric(
                "Best validation accuracy",
                f"{result['best_validation_accuracy']:.2%}",
                chart_data=accuracy_values,
                chart_type="line",
                border=True,
            )
            st.caption("Epoch scores: " + " · ".join(
                f"{row['epoch']}: {row['validation_accuracy']:.2%}" for row in history
            ))
        else:
            st.caption("Run the baseline again to save the epoch-by-epoch scores.")
    with right:
        st.markdown("**Run configuration**")
        st.json({key: result[key] for key in [
            "seed", "epochs", "batch_size", "learning_rate", "dropout"
        ]})

st.divider()
st.subheader("QIEA pilot: MNIST CNN")
qea_result = None
if not QEA_RESULT_FILE.exists():
    st.write("No QIEA search is saved yet. Select **Run QIEA prototype** in the sidebar.")
else:
    with QEA_RESULT_FILE.open(encoding="utf-8") as result_file:
        qea_result = json.load(result_file)
    best = qea_result["best_trial"]
    best_metric, budget_metric, time_metric = st.columns(3)
    best_metric.metric(
        "Best subset validation accuracy", f"{best['validation_accuracy']:.2%}"
    )
    budget_metric.metric("CNN evaluations", str(qea_result["evaluation_budget"]))
    time_metric.metric("Search time", f"{qea_result['elapsed_seconds']:.1f} sec")
    st.caption(
        f"Prototype only: each candidate used {qea_result['max_train_samples']:,} "
        f"training and {qea_result['max_validation_samples']:,} validation examples. "
        "These subset scores are not directly comparable to the full-split baseline above."
    )

    trials = qea_result["trials"]
    best_so_far = []
    current_best = 0.0
    for trial in trials:
        current_best = max(current_best, trial["validation_accuracy"])
        best_so_far.append(current_best)
    trend, config_column = st.columns([1.2, 1])
    with trend:
        st.markdown("**Best validation score by candidate evaluation**")
        st.metric(
            "Best-so-far subset accuracy",
            f"{current_best:.2%}",
            chart_data=best_so_far,
            chart_type="line",
            border=True,
        )
    with config_column:
        st.markdown("**Best observed settings**")
        st.json(best["config"])

    with st.expander("Show all QIEA candidate evaluations"):
        for trial in trials:
            config = trial["config"]
            st.markdown(
                f"**Evaluation {trial['evaluation']} · Generation {trial['generation']}**  "
                f"\nValidation accuracy: {trial['validation_accuracy']:.2%} · "
                f"Learning rate: {config['learning_rate']:.5g} · "
                f"Batch size: {config['batch_size']} · "
                f"Optimizer: {config['optimizer']} · Dropout: {config['dropout']:.2f}"
            )

st.divider()
st.subheader("Random Search reference")
random_result = None
if not RANDOM_RESULT_FILE.exists():
    st.write("No Random Search reference run is saved yet. Select it in the sidebar.")
else:
    with RANDOM_RESULT_FILE.open(encoding="utf-8") as result_file:
        random_result = json.load(result_file)
    random_best = random_result["best_trial"]
    random_metric, random_budget, random_time = st.columns(3)
    random_metric.metric(
        "Best subset validation accuracy", f"{random_best['validation_accuracy']:.2%}"
    )
    random_budget.metric("CNN evaluations", str(random_result["evaluation_budget"]))
    random_time.metric("Search time", f"{random_result['elapsed_seconds']:.1f} sec")

    random_trials = random_result["trials"]
    random_best_so_far = []
    current_random_best = 0.0
    for trial in random_trials:
        current_random_best = max(current_random_best, trial["validation_accuracy"])
        random_best_so_far.append(current_random_best)
    st.metric(
        "Random Search best-so-far subset accuracy",
        f"{current_random_best:.2%}",
        chart_data=random_best_so_far,
        chart_type="line",
        border=True,
    )
    st.markdown("**Best Random Search settings**")
    st.json(random_best["config"])
    with st.expander("Show all Random Search candidate evaluations"):
        for trial in random_trials:
            config = trial["config"]
            st.markdown(
                f"**Evaluation {trial['evaluation']}**  "
                f"\nValidation accuracy: {trial['validation_accuracy']:.2%} · "
                f"Learning rate: {config['learning_rate']:.5g} · "
                f"Batch size: {config['batch_size']} · "
                f"Optimizer: {config['optimizer']} · Dropout: {config['dropout']:.2f}"
            )

if qea_result is not None and random_result is not None:
    st.divider()
    st.subheader("Matched-budget prototype comparison")
    qea_score = qea_result["best_trial"]["validation_accuracy"]
    random_score = random_result["best_trial"]["validation_accuracy"]
    qea_column, random_column = st.columns(2)
    qea_column.metric("QIEA best subset score", f"{qea_score:.2%}")
    random_column.metric("Random Search best subset score", f"{random_score:.2%}")
    st.caption(
        "Both runs use 12 evaluations, the same fixed training/validation subsets, "
        "one epoch per candidate, and the same seed. This is a single-seed prototype; "
        "repeat runs are needed before drawing general conclusions."
    )

st.divider()
st.subheader("What this review demo shows")
st.markdown(
    """
    - **Current prototype:** MNIST loading, a fixed train/validation split, reproducible CNN training, and validation results.
    - **Pilot comparison:** QIEA and Random Search each have 12 candidate evaluations on the same subset and training fidelity; repeated seeds are still needed.
    - **Target framework:** model adapters for MLP/CNN workloads across MNIST, Fashion-MNIST, and CIFAR-10, with model-specific search spaces.
    - **Final study:** compare methods within each workload, track compute as well as candidate count, and keep the test set untouched during tuning.
    """
)
