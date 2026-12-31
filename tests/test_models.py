"""Builds and trains every network for a moment on made-up data. No downloads."""
import pytest

torch = pytest.importorskip("torch")

SHAPES = {"tabular": (20,), "lstm": (20,), "mri": (1, 32, 32), "resnet": (1, 64, 64)}


@pytest.mark.parametrize("kind", SHAPES)
@pytest.mark.parametrize("bit", [0, 1])
def test_train_test_and_save(kind, bit, tmp_path):
    from qubittune.search_space import SPACES, bits_needed, decode_choices
    from qubittune.trainer import test_and_save, train
    choices = SPACES[kind]
    config = decode_choices([bit] * sum(bits_needed(c) for c in choices.values()), choices)
    config["batch_size"] = 16
    data = {"n_classes": 3, "classes": ["a", "b", "c"], "class_weights": torch.ones(3)}
    for part, n in (("train", 33), ("val", 12), ("test", 12)):
        data[f"x_{part}"] = torch.randn(n, *SHAPES[kind])
        data[f"y_{part}"] = torch.arange(n) % 3
    model, score, history = train(kind, config, data, 2, 1, "macro-F1", pretrained=False)
    assert 0 <= score <= 1 and len(history) == 2
    result = test_and_save(model, kind, config, data, tmp_path / "m")
    assert sum(map(sum, result["confusion"])) == 12 and (tmp_path / "m.pt").exists()
