"""Checks that need neither PyTorch training nor downloads."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "website"))
from qubittune.metrics import confusion_matrix, scores
from qubittune.qea import QubitPopulation
from qubittune.ranking import filtered_ranks, summarize
from qubittune.search import METHODS, search, trials_per_generation
from qubittune.tabular import prepare
from qubittune.workloads import WORKLOADS, space_for

GOOD = {"workload": "mnist-cnn", "methods": ["qea"], "seeds": [1], "population": 4,
        "generations": 2, "epochs": 1, "train_samples": 500, "val_samples": 200,
        "final_epochs": 0}


@pytest.fixture
def client():
    import server
    return server.app.test_client()


def test_pages_load(client):
    for url in ("/", "/app.js", "/api/options", "/api/runs", "/api/baselines", "/api/job"):
        assert client.get(url).status_code == 200


def test_every_saved_run_opens(client):
    for run in client.get("/api/runs").json:
        detail = client.get("/api/runs/" + run["id"]).json
        assert sum(p["bits"] for p in detail["space"]) == len(detail["run"]["trials"][0]["bits"])


def test_infinite_loss_is_readable_by_browsers(client, tmp_path, monkeypatch):
    import server
    monkeypatch.setattr(server, "RUNS", tmp_path)
    (tmp_path / "a.json").write_text(
        '{"workload": "mnist-cnn", "trials": [{"history": [{"train_loss": Infinity, "val_loss": NaN}]}]}')

    def refuse(name):
        raise AssertionError(f"{name} is not valid JSON")
    body = json.loads(client.get("/api/runs/a").text, parse_constant=refuse)
    assert body["run"]["trials"][0]["history"][0] == {"train_loss": None, "val_loss": None}


def test_unknown_or_unsafe_run_is_404(client):
    assert client.get("/api/runs/nope").status_code == 404
    assert client.get("/api/runs/..%2F..%2Fapp").status_code == 404


@pytest.mark.parametrize("bad", [{"workload": "x"}, {"methods": []}, {"methods": ["x"]},
                                 {"seeds": []}, {"seeds": ["a"]}, {"population": 1},
                                 {"epochs": 999}, {"epochs": None}])
def test_bad_settings_are_refused(client, bad):
    r = client.post("/api/job", json={**GOOD, **bad})
    assert r.status_code == 400 and r.json["error"]


def csv(rows=200, classes=2):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"size": rng.normal(size=rows), "colour": rng.choice(["red", "blue"], rows),
                         "kind": [f"c{i % classes}" for i in range(rows)]})


def send(client, frame, target, headers={"X-QubitTune": "1"}):
    file = io.BytesIO(frame.to_csv(index=False).encode())
    return client.post("/api/dataset", headers=headers, data={"file": (file, "a.csv"), "target": target})


def test_upload(client, tmp_path, monkeypatch):
    import server
    monkeypatch.setattr(server, "CUSTOM", tmp_path)
    assert send(client, csv(), "kind").json == {"rows": 200, "columns": 2, "classes": 2}
    assert (tmp_path / "dataset.csv").exists()
    assert send(client, csv(), "wrong").status_code == 400
    assert send(client, csv(rows=20), "kind").status_code == 400
    assert send(client, csv(classes=1), "kind").status_code == 400
    assert send(client, csv(), "kind", {}).status_code == 403


def test_own_csv_has_no_missing_values_and_no_shared_rows():
    frame = csv(300)
    frame.loc[::7, "size"] = None
    d = prepare(frame, "kind", 1)
    assert not any(np.isnan(d[f"x_{p}"]).any() for p in ("train", "val", "test"))
    assert sum(len(d[f"y_{p}"]) for p in ("train", "val", "test")) == len(frame.drop_duplicates())


def test_rotation_goes_both_ways_and_never_locks():
    q = QubitPopulation(2, 4)
    q.learn([[1, 0]] * 4, [0.5] * 4, [1, 0])
    p = np.sin(q.theta) ** 2
    assert (p[:, 0] > 0.5).all() and (p[:, 1] < 0.5).all()
    for _ in range(50):
        q.learn([[1, 0]] * 4, [0.5] * 4, [1, 0])
    p = np.sin(q.theta) ** 2
    assert p.max() < 0.91 and p.min() > 0.09


@pytest.mark.parametrize("workload", WORKLOADS)
@pytest.mark.parametrize("method", [m for m in METHODS if m != "tpe"])
def test_every_method_on_every_space(workload, method):
    _, widths, decode = space_for(workload)
    r = search(method, lambda c, e: c["learning_rate"], 4, 5, 1, 1, widths, decode)
    assert r["evaluations"] == 5 * trials_per_generation(method, 4)
    screened = [tuple(t["bits"]) for t in r["trials"] if t["epochs"] == 1]
    assert len(set(screened)) == 20                     # nothing is trained twice


def test_a_failed_trial_does_not_stop_the_search():
    def evaluate(config, epochs):
        if config["batch_size"] == 32:
            raise RuntimeError("out of memory")
        return 0.5
    r = search("random", evaluate, 4, 10, 1)
    assert r["best_trial"]["validation_accuracy"] == 0.5 and any("error" in t for t in r["trials"])


def test_a_bug_in_every_trial_stops_the_search():
    with pytest.raises(ZeroDivisionError):
        search("random", lambda c, e: 1 / 0, 4, 5, 1)


def test_metrics_by_hand():
    m = scores(confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1], 2))
    assert m["accuracy"] == 0.75 and abs(m["macro-F1"] - (2 / 3 + 0.8) / 2) < 1e-9


def test_filtered_ranks():
    r = filtered_ranks([[0.9, 0.8, 0.7, 0.1], [0.5] * 4], [2, 0], [{0, 2}, {0}])
    assert r.tolist() == [2.0, 2.5] and 0 < summarize(r)["mrr"] < 1
