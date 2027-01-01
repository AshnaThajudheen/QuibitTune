"""Sample ConceptNet-style link prediction: data loading, DistMult model, MRR / Hits@10.

Runs as is on a small made-up graph. To use real ConceptNet, replace
make_toy_triples() with load_conceptnet("assertions.csv").
"""
import csv
import random

import torch
from torch import nn


def load_conceptnet(path, max_facts=100_000):
    """Read English-only (subject, relation, object) triples from assertions.csv."""
    triples = set()
    with open(path, encoding="utf-8") as file:
        for row in csv.reader(file, delimiter="\t"):
            relation, start, end = row[1], row[2], row[3]
            if start.startswith("/c/en/") and end.startswith("/c/en/"):
                # "/c/en/dog/n/wn/animal" -> "dog"
                triples.add((start.split("/")[3], relation.split("/")[2], end.split("/")[3]))
            if len(triples) >= max_facts:
                break
    return sorted(triples)


def make_toy_triples(groups=8, per_group=12, seed=0):
    """Items belong to a group (IsA) and are similar to others in it (SimilarTo)."""
    rng = random.Random(seed)
    triples = []
    for g in range(groups):
        items = [f"item{g}_{i}" for i in range(per_group)]
        triples += [(item, "IsA", f"group{g}") for item in items]
        for a in items:
            for b in rng.sample(items, 4):
                if a != b:
                    triples.append((a, "SimilarTo", b))
    return triples


def build_ids(triples):
    entities = sorted({x for h, _, t in triples for x in (h, t)})
    relations = sorted({r for _, r, _ in triples})
    e, r = {n: i for i, n in enumerate(entities)}, {n: i for i, n in enumerate(relations)}
    return torch.tensor([(e[h], r[rel], e[t]) for h, rel, t in triples]), len(e), len(r)


class DistMult(nn.Module):
    """Score(h, r, t) = sum(h * r * t). Higher means the fact is more plausible."""

    def __init__(self, n_entities, n_relations, dim=32):
        super().__init__()
        self.entity = nn.Embedding(n_entities, dim)
        self.relation = nn.Embedding(n_relations, dim)
        nn.init.xavier_uniform_(self.entity.weight)
        nn.init.xavier_uniform_(self.relation.weight)

    def scores_for_all_tails(self, h, r):
        return (self.entity(h) * self.relation(r)) @ self.entity.weight.T

    def forward(self, h, r, t):
        return (self.entity(h) * self.relation(r) * self.entity(t)).sum(-1)


def train(model, train_set, n_entities, epochs=200, lr=0.01, negatives=10, seed=0):
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    h, r, t = train_set.T
    for _ in range(epochs):
        optimizer.zero_grad()
        positive = model(h, r, t)
        # Negative examples: replace the true tail with a random entity.
        fake = torch.randint(0, n_entities, (negatives, len(t)))
        negative = model(h.expand(negatives, -1), r.expand(negatives, -1), fake)
        loss = nn.functional.softplus(-positive).mean() + nn.functional.softplus(negative).mean()
        loss.backward()
        optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, test_set, known_facts):
    """Filtered ranking: other true tails are not counted against the model."""
    ranks = []
    for h, r, t in test_set.tolist():
        scores = model.scores_for_all_tails(torch.tensor([h]), torch.tensor([r]))[0]
        for other in known_facts.get((h, r), ()):
            if other != t:
                scores[other] = float("-inf")
        ranks.append((scores > scores[t]).sum().item() + 1)
    ranks = torch.tensor(ranks, dtype=torch.float)
    return {"MRR": (1 / ranks).mean().item(), "Hits@10": (ranks <= 10).float().mean().item()}


if __name__ == "__main__":
    triples = make_toy_triples()
    data, n_entities, n_relations = build_ids(triples)
    data = data[torch.randperm(len(data), generator=torch.Generator().manual_seed(0))]
    n_test = len(data) // 10
    test_set, train_set = data[:n_test], data[n_test:]

    known = {}
    for h, r, t in data.tolist():
        known.setdefault((h, r), set()).add(t)

    model = DistMult(n_entities, n_relations, dim=32)
    loss = train(model, train_set, n_entities)
    print(f"{n_entities} entities, {n_relations} relations, "
          f"{len(train_set)} train / {len(test_set)} test facts, final loss {loss:.3f}")
    print(evaluate(model, test_set, known))
