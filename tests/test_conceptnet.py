"""Trains each ConceptNet model for a moment on made-up triples. No download."""
import random

import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("model", ["distmult", "complex", "transe", "rotate"])
@pytest.mark.parametrize("loss", ["softplus", "margin"])
def test_conceptnet_models_learn(tmp_path, model, loss):
    from qubittune.conceptnet import ConceptNet
    rng = random.Random(0)
    rows = [(f"e{i}", r, f"e{(i + k) % 40}") for i in range(40)
            for r, k in (("IsA", 1), ("UsedFor", 5), ("PartOf", 9))]
    rng.shuffle(rows)
    for name, part in (("train", rows), ("valid", rows[:10]), ("test", rows[10:20])):
        (tmp_path / f"{name}.tsv").write_text("".join("\t".join(x) + "\n" for x in part))
    graph = ConceptNet(tmp_path)
    config = dict(learning_rate=0.01, model=model, dim=32, batch_size=64, negatives=8,
                  regularization=0.0, optimizer="Adam", loss=loss)
    _, curve = graph._train(config, 30, 0)
    assert curve[-1]["train_loss"] < curve[0]["train_loss"]
    assert 0 < graph.evaluate(config, 1, 0)["score"] <= 1
    result = graph.test(config, 1, 0, tmp_path / "m.pt")
    assert set(result["test_metrics"]) == {"MRR", "Hits@1", "Hits@10"}
    assert (tmp_path / "m.pt").exists()
