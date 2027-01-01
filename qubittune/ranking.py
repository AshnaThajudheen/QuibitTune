"""Filtered ranking metrics for link prediction (plain NumPy, unit tested)."""
import numpy as np


def filtered_ranks(scores, targets, known):
    """scores: [queries, entities]. targets: right entity per query.
    known: for each query, ALL entities known to be right (they are not counted
    as mistakes). Ties count as half, so a constant model gets no credit."""
    ranks = []
    for row, target, others in zip(np.asarray(scores), targets, known):
        value = row[target]
        keep = np.ones(len(row), bool)
        keep[list(others)] = False
        keep[target] = False
        rest = row[keep]
        ranks.append(1 + (rest > value).sum() + 0.5 * (rest == value).sum())
    return np.array(ranks, float)


def summarize(ranks):
    return {"mrr": float((1 / ranks).mean()), "hits@1": float((ranks <= 1).mean()),
            "hits@10": float((ranks <= 10).mean())}
