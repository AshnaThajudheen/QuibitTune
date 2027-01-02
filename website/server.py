"""QubitTune website. Run: python website/server.py   then open http://127.0.0.1:5000"""
import json
import re
import subprocess
import sys
import threading
from pathlib import Path

import pandas as pd
from flask import Flask, abort, jsonify, request, send_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qubittune.search import METHODS, trials_per_generation  # noqa: E402
from qubittune.tabular import check_csv  # noqa: E402
from qubittune.workloads import NEEDS, WORKLOADS, metric_for, space_for  # noqa: E402

RUNS = ROOT / "results" / "runs"
BASELINE = ROOT / "results" / "baseline"
LOG = ROOT / "results" / "last_job.log"
MODELS = ROOT / "models"
CUSTOM = ROOT / "data" / "custom"
LIMITS = {"population": (2, 20), "generations": (1, 50), "epochs": (1, 100),
          "train_samples": (500, 50000), "val_samples": (200, 10000),
          "final_epochs": (0, 100)}

app = Flask(__name__, static_folder="static", static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024      # uploads up to 50 MB
lock = threading.Lock()
job = {"process": None, "total": 0, "stopped": False, "metric": "accuracy"}


def read_run(path):
    """A failed training can save a loss of Infinity or NaN. Browsers cannot read
    those, so they become null and the charts leave them out."""
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None)


@app.get("/")
def home():
    return app.send_static_file("index.html")


@app.get("/api/options")
def options():
    ready = [w for w, (data, _) in WORKLOADS.items()
             if data not in NEEDS or (ROOT / NEEDS[data]).exists()]
    return jsonify(workloads=list(WORKLOADS), ready=ready, methods=METHODS, limits=LIMITS)


@app.get("/api/runs")
def runs():
    """Every saved search, without its trials."""
    found = []
    for path in sorted(RUNS.glob("*.json")):
        try:
            run = read_run(path)
            s = run["settings"]
            found.append({
                "id": path.stem, "workload": run["workload"], "method": run["method"],
                "seed": run["seed"], "metric": run.get("metric", "accuracy"),
                "validation": run["best_trial"]["validation_accuracy"],
                "test": run.get("test_score", run.get("test_accuracy")),
                "trials": run["evaluations"], "epochs_used": run["training_epochs"],
                "seconds": run["elapsed_seconds"],
                "settings": {k: s[k] for k in LIMITS}})
        except (ValueError, KeyError, OSError):
            continue                       # half-written or foreign file
    return jsonify(found)


@app.get("/api/runs/<run_id>")
def run_detail(run_id):
    path = RUNS / f"{run_id}.json"
    if not re.fullmatch(r"[\w-]+", run_id) or not path.is_file():
        abort(404)
    run = read_run(path)
    names, widths, _ = space_for(run["workload"])
    files = [kind for kind in ("pt", "onnx") if (MODELS / f"{run_id}.{kind}").is_file()]
    return jsonify(run=run, files=files,
                   space=[{"name": n, "bits": w} for n, w in zip(names, widths)])


@app.get("/api/models/<run_id>.<kind>")
def download(run_id, kind):
    path = MODELS / f"{run_id}.{kind}"
    if not re.fullmatch(r"[\w-]+", run_id) or kind not in ("pt", "onnx") or not path.is_file():
        abort(404)
    return send_file(path, as_attachment=True)


@app.post("/api/dataset")
def upload():
    """Accept one CSV with a target column. It becomes the custom-csv workload."""
    if request.headers.get("X-QubitTune") != "1":     # other sites cannot send this
        abort(403)
    file, target = request.files.get("file"), request.form.get("target", "").strip()
    if not file or not target:
        return jsonify(error="Choose a CSV file and name its target column."), 400
    if job["process"] and job["process"].poll() is None:
        return jsonify(error="A search is running. Wait for it before changing the data."), 409
    try:
        frame = pd.read_csv(file)
        check_csv(frame.dropna(subset=[target]) if target in frame else frame, target)
    except (ValueError, UnicodeDecodeError) as error:   # pandas parse errors are ValueErrors
        return jsonify(error=f"This file cannot be used. {error}"), 400
    CUSTOM.mkdir(parents=True, exist_ok=True)
    frame.to_csv(CUSTOM / "dataset.csv", index=False)
    (CUSTOM / "target.txt").write_text(target, encoding="utf-8")
    return jsonify(rows=len(frame), columns=frame.shape[1] - 1,
                   classes=int(frame[target].nunique()))


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="The file is larger than 50 MB."), 413


@app.get("/api/baselines")
def baselines():
    result = {}
    for folder in ("unsw", "mri"):
        frames = {}
        for path in sorted((BASELINE / folder).glob("*.csv")):
            frame = pd.read_csv(path)
            if {"method", "test_f1", "val_f1", "test_accuracy"} <= set(frame):
                frames.setdefault(frame.to_csv(), frame)      # ignore copied files
        if not frames:
            continue
        data = pd.concat(frames.values())
        result[folder] = {"seeds": len(frames), "methods": [
            {"method": m, "test_f1": g["test_f1"].tolist(),
             "val_f1": g["val_f1"].tolist(), "test_accuracy": g["test_accuracy"].tolist(),
             "seconds": g["search_seconds"].tolist()}
            for m, g in data.groupby("method")]}
    return jsonify(result)


@app.post("/api/job")
def start():
    body = request.get_json()              # also rejects plain cross-site form posts
    try:
        workload, methods = body["workload"], body["methods"]
        seeds = [int(s) for s in body["seeds"]]
        values = {k: int(body[k]) for k in LIMITS}
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Fill in every field with whole numbers."), 400
    if workload not in WORKLOADS or not methods or not set(methods) <= set(METHODS):
        return jsonify(error="Choose a workload and at least one method."), 400
    if not 1 <= len(seeds) <= 20 or min(seeds) < 0:
        return jsonify(error="Give 1 to 20 seeds, each 0 or higher."), 400
    for name, (low, high) in LIMITS.items():
        if not low <= values[name] <= high:
            label = name.replace("_", " ").capitalize()
            return jsonify(error=f"{label} must be from {low} to {high}."), 400
    needed = NEEDS.get(WORKLOADS[workload][0])
    if needed and not (ROOT / needed).exists():
        return jsonify(error=f"The data for this workload is missing: {needed}. "
                             "The README says where to get it."), 400
    command = [sys.executable, "-u", "-m", "qubittune.experiment", "--workloads", workload,
               "--methods", *methods, "--seeds", *map(str, seeds)]
    for name, value in values.items():
        command += ["--" + name.replace("_", "-"), str(value)]
    per_seed = values["generations"] * sum(
        trials_per_generation(m, values["population"]) for m in methods)
    with lock:
        if job["process"] and job["process"].poll() is None:
            return jsonify(error="A search is already running. Stop it or wait."), 409
        LOG.parent.mkdir(exist_ok=True)
        with open(LOG, "w", encoding="utf-8") as log:
            job.update(stopped=False, total=len(seeds) * per_seed, metric=metric_for(workload),
                       process=subprocess.Popen(command, cwd=ROOT, stdout=log,
                                                stderr=subprocess.STDOUT))
    return jsonify(ok=True)


@app.get("/api/job")
def status():
    process = job["process"]
    if process is None:
        return jsonify(state="idle")
    code = process.poll()
    state = ("running" if code is None else "stopped" if job["stopped"]
             else "finished" if code == 0 else "failed")
    text = LOG.read_text(encoding="utf-8", errors="replace")
    series = []
    for line in text.splitlines():
        if m := re.fullmatch(r"(\S+) \| (\w+) \| seed (\d+)", line):
            series.append({"method": m[2], "seed": int(m[3]), "trials": []})
        elif (m := re.match(r"  trial \d+ \(gen \d+, (\d+) ep\): ([\d.]+)", line)) and series:
            series[-1]["trials"].append({"epochs": int(m[1]), "validation_accuracy": float(m[2])})
    return jsonify(state=state, total=job["total"], series=series, metric=job["metric"],
                   done=sum(len(s["trials"]) for s in series),
                   log=text.splitlines()[-25:])


@app.post("/api/job/stop")
def stop():
    with lock:
        if job["process"] and job["process"].poll() is None:
            job["stopped"] = True
            job["process"].terminate()
    return jsonify(ok=True)


if __name__ == "__main__":
    # Only this computer can open the site.
    app.run(host="127.0.0.1", port=5000, threaded=True)
