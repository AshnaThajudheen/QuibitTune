"""Fast checks that need no dataset download. Run: python -m pytest"""
import torch

from qubittune.evaluate_candidate import evaluate_candidate
from qubittune.model import SimpleCNN
from qubittune.search import METHODS, search
from qubittune.search_space import DEPTH_VALUES, WIDTH_VALUES, decode


def test_every_architecture_builds():
    for depth in DEPTH_VALUES:
        for width in WIDTH_VALUES:
            assert SimpleCNN(depth, width)(torch.zeros(2, 1, 28, 28)).shape == (2, 10)


def test_candidate_trains():
    x, y = torch.randn(64, 1, 28, 28), torch.randint(0, 10, (64,))
    assert 0 <= evaluate_candidate(decode([0] * 16), x, y, x, y) <= 1


def test_mlp_on_colour_images():
    x, y = torch.randn(32, 3, 32, 32), torch.randint(0, 10, (32,))
    for kind in ("cnn", "mlp"):
        assert 0 <= evaluate_candidate(decode([0] * 16), x, y, x, y, kind=kind) <= 1


def test_every_method_runs():
    for method in METHODS:
        result = search(method, lambda c, e: c["learning_rate"], 4, 2)
        assert result["evaluations"] == (14 if method.endswith("halving") else 8)
