import json
from pathlib import Path

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="QubitTune Results",
    page_icon="Q",
    layout="wide",
)

# -----------------------------
# Styling
# -----------------------------
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    .title {
        font-size: 38px;
        font-weight: 700;
        margin-bottom: 2px;
    }

    .subtitle {
        color: #666;
        font-size: 17px;
        margin-bottom: 25px;
    }

    .metric-card {
        border: 1px solid #ddd;
        border-radius: 10px;
        padding: 18px;
        background: #fafafa;
    }

    .metric-label {
        color: #666;
        font-size: 14px;
    }

    .metric-value {
        font-size: 28px;
        font-weight: 700;
        margin-top: 5px;
    }

    .section-title {
        font-size: 24px;
        font-weight: 650;
        margin-top: 30px;
        margin-bottom: 15px;
    }

    .best-box {
        border: 1px solid #ddd;
        border-radius: 10px;
        padding: 20px;
        background: white;
    }

    .accuracy {
        font-size: 25px;
        font-weight: 700;
        margin-top: 15px;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------
# Helpers
# -----------------------------
def find_result(filename):
    matches = list(ROOT.glob(f"results/**/{filename}"))
    return matches[0] if matches else None


def load_json(path):
    if not path:
        return None

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        st.error(f"Could not read {path}: {e}")
        return None


def get_trials(result):
    if not isinstance(result, dict):
        return []

    return result.get("trials", [])


def accuracy(trial):
    return float(trial.get("validation_accuracy", 0))


def best_trial(trials):
    if not trials:
        return None

    return max(trials, key=accuracy)


def best_so_far(trials):
    values = []
    best = 0.0

    for trial in trials:
        best = max(best, accuracy(trial))
        values.append(best * 100)

    return values


def pct(value):
    return f"{float(value) * 100:.2f}%"


# -----------------------------
# Load results
# -----------------------------
qea_path = find_result("qea_history.json")
random_path = find_result("random_search_history.json")

qea = load_json(qea_path)
random_result = load_json(random_path)

qea_trials = get_trials(qea)
random_trials = get_trials(random_result)

qea_best = best_trial(qea_trials)
random_best = best_trial(random_trials)


# -----------------------------
# Header
# -----------------------------
st.markdown(
    '<div class="title">QubitTune</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Experimental Results Dashboard — CNN Hyperparameter Optimization</div>',
    unsafe_allow_html=True
)


if not qea_trials and not random_trials:

    st.warning(
        "No experiment results found. Run QIEA and Random Search first."
    )

    st.stop()


# -----------------------------
# Experimental Overview
# -----------------------------
st.markdown(
    '<div class="section-title">Experimental Overview</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

qea_accuracy = accuracy(qea_best) if qea_best else 0
random_accuracy = accuracy(random_best) if random_best else 0

qea_runtime = qea.get("elapsed_seconds") if qea else None
random_runtime = random_result.get("elapsed_seconds") if random_result else None

with c1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">QIEA Best Validation</div>
            <div class="metric-value">{pct(qea_accuracy)}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with c2:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Random Search Best</div>
            <div class="metric-value">{pct(random_accuracy)}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with c3:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">QIEA Evaluations</div>
            <div class="metric-value">{len(qea_trials)}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with c4:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Random Evaluations</div>
            <div class="metric-value">{len(random_trials)}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# -----------------------------
# Accuracy Comparison
# -----------------------------
st.markdown(
    '<div class="section-title">Validation Accuracy Comparison</div>',
    unsafe_allow_html=True
)

comparison = pd.DataFrame({
    "Method": ["QIEA", "Random Search"],
    "Accuracy": [
        qea_accuracy * 100,
        random_accuracy * 100
    ]
})

st.bar_chart(
    comparison.set_index("Method"),
    y_label="Validation Accuracy (%)"
)

# -----------------------------
# Best Configurations
# -----------------------------
st.markdown(
    '<div class="section-title">Best Configurations</div>',
    unsafe_allow_html=True
)

left, right = st.columns(2)


def configuration_dataframe(trial):
    config = trial.get("config", {})

    return pd.DataFrame({
        "Parameter": [
            "Learning Rate",
            "Batch Size",
            "Optimizer",
            "Dropout",
            "Weight Decay",
            "Depth",
            "Width",
        ],
        "Value": [
            config.get("learning_rate", "—"),
            config.get("batch_size", "—"),
            config.get("optimizer", "—"),
            config.get("dropout", "—"),
            config.get("weight_decay", "—"),
            config.get("depth", "—"),
            config.get("width", "—"),
        ],
    })


with left:
    st.subheader("QIEA")

    if qea_best:
        st.metric(
            "Best Validation Accuracy",
            pct(accuracy(qea_best))
        )

        if qea:
            st.write(
                f"Evaluations: {qea.get('evaluations', len(qea_trials))}"
            )

            if qea.get("elapsed_seconds") is not None:
                st.write(
                    f"Runtime: {qea['elapsed_seconds']:.1f} seconds"
                )

        st.dataframe(
            configuration_dataframe(qea_best),
            width="stretch",
            hide_index=True
        )

with right:
    st.subheader("Random Search")

    if random_best:
        st.metric(
            "Best Validation Accuracy",
            pct(accuracy(random_best))
        )

        if random_result:
            st.write(
                f"Evaluations: "
                f"{random_result.get('evaluations', len(random_trials))}"
            )

            if random_result.get("elapsed_seconds") is not None:
                st.write(
                    f"Runtime: "
                    f"{random_result['elapsed_seconds']:.1f} seconds"
                )

        st.dataframe(
            configuration_dataframe(random_best),
            width="stretch",
            hide_index=True
        )
# -----------------------------
# Convergence
# -----------------------------
st.markdown(
    '<div class="section-title">Convergence</div>',
    unsafe_allow_html=True
)

convergence_data = {}

if qea_trials:
    convergence_data["QIEA"] = best_so_far(qea_trials)

if random_trials:
    convergence_data["Random Search"] = best_so_far(random_trials)

if convergence_data:

    max_len = max(len(v) for v in convergence_data.values())

    df = pd.DataFrame({
        key: pd.Series(value)
        for key, value in convergence_data.items()
    })

    df.index = range(1, len(df) + 1)
    df.index.name = "Evaluation"

    st.line_chart(
        df,
        y_label="Best-so-far Validation Accuracy (%)"
    )


# -----------------------------
# Evaluation History
# -----------------------------
st.markdown(
    '<div class="section-title">Evaluation History</div>',
    unsafe_allow_html=True
)


def history_table(trials):
    rows = []

    for trial in trials:

        config = trial.get("config", {})

        rows.append({
            "Evaluation": trial.get("evaluation", "—"),
            "Validation Accuracy": f"{accuracy(trial) * 100:.2f}%",
            "Learning Rate": config.get("learning_rate", "—"),
            "Batch Size": config.get("batch_size", "—"),
            "Optimizer": config.get("optimizer", "—"),
            "Dropout": config.get("dropout", "—"),
            "Weight Decay": config.get("weight_decay", "—"),
            "Depth": config.get("depth", "—"),
            "Width": config.get("width", "—"),
        })

    return pd.DataFrame(rows)


tab1, tab2 = st.tabs(["QIEA", "Random Search"])

with tab1:
    if qea_trials:
        st.dataframe(
            history_table(qea_trials),
            width="stretch",
            hide_index=True
        )
    else:
        st.info("No QIEA evaluations available.")

with tab2:
    if random_trials:
        st.dataframe(
            history_table(random_trials),
            width="stretch",
            hide_index=True
        )
    else:
        st.info("No Random Search evaluations available.")


# -----------------------------
# Footer
# -----------------------------
st.divider()

st.caption(
    "QubitTune • Experimental results from the current CNN hyperparameter optimization runs"
)