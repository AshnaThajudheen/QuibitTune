"""Every workload: name -> (dataset, model kind). Light to import (no PyTorch)."""
from functools import partial

from .search_space import BIT_WIDTHS, NAMES, SPACES, bits_needed, decode, decode_choices

WORKLOADS = {
    "mnist-mlp": ("mnist", "mlp"),
    "mnist-cnn": ("mnist", "cnn"),
    "fashion-cnn": ("fashion", "cnn"),
    "cifar10-cnn": ("cifar10", "cnn"),
    "unsw-mlp": ("unsw", "tabular"),
    "unsw-lstm": ("unsw", "lstm"),
    "mri-cnn": ("mri", "mri"),
    "mri-resnet": ("mri", "resnet"),
    "conceptnet-kg": ("conceptnet", "kg"),
    "custom-csv": ("custom", "tabular"),
}
# A file that must exist before the workload can start.
NEEDS = {"unsw": "data/UNSW-NB15", "mri": "data/BRAIN_TUMOR_MRI/Training",
         "conceptnet": "data/conceptnet/train.tsv", "custom": "data/custom/dataset.csv"}


def space_for(workload):
    """Returns (parameter names, bits per parameter, decode function)."""
    kind = WORKLOADS[workload][1]
    if kind not in SPACES:
        return NAMES, BIT_WIDTHS, decode
    choices = SPACES[kind]
    return (tuple(choices), tuple(bits_needed(c) for c in choices.values()),
            partial(decode_choices, choices=choices))


def metric_for(workload):
    """Accuracy misleads when classes are uneven, so those workloads use macro-F1."""
    dataset = WORKLOADS[workload][0]
    return {"conceptnet": "MRR", "unsw": "macro-F1", "mri": "macro-F1",
            "custom": "macro-F1"}.get(dataset, "accuracy")
