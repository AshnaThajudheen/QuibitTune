"""ConceptNet link prediction with four embedding models, in plain PyTorch."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .ranking import filtered_ranks, summarize

GAMMA = 12.0      # shifts distance scores so that good triples score above zero


class KGModel(nn.Module):
    def __init__(self, kind, n_entities, n_relations, dim):
        super().__init__()
        self.kind = kind
        self.ent = nn.Embedding(n_entities, dim)
        self.rel = nn.Embedding(n_relations, dim // 2 if kind == "rotate" else dim)
        nn.init.normal_(self.ent.weight, std=0.1)
        nn.init.normal_(self.rel.weight, std=0.1)
        if kind == "rotate":                         # relations are rotation angles
            nn.init.uniform_(self.rel.weight, -np.pi, np.pi)

    def score(self, h, r, t):
        """Vectors in, score out. Shapes broadcast: [B,1,d] against [B,K,d]."""
        if self.kind == "distmult":
            return (h * r * t).sum(-1)
        if self.kind == "transe":
            return GAMMA - (h + r - t).abs().sum(-1)
        h_re, h_im = h.chunk(2, -1)
        t_re, t_im = t.chunk(2, -1)
        if self.kind == "complex":
            r_re, r_im = r.chunk(2, -1)
            return ((h_re * r_re - h_im * r_im) * t_re
                    + (h_re * r_im + h_im * r_re) * t_im).sum(-1)
        r_re, r_im = torch.cos(r), torch.sin(r)      # rotate
        d_re = h_re * r_re - h_im * r_im - t_re
        d_im = h_re * r_im + h_im * r_re - t_im
        return GAMMA - (d_re ** 2 + d_im ** 2 + 1e-9).sqrt().sum(-1)


class ConceptNet:
    def __init__(self, folder="data/conceptnet", valid_limit=2000):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        raw = {s: [line.split("\t") for line in
                   (Path(folder) / f"{s}.tsv").read_text(encoding="utf-8").splitlines()]
               for s in ("train", "valid", "test")}
        self.entities = sorted({e for h, _, t in raw["train"] for e in (h, t)})
        self.relations = sorted({r for _, r, _ in raw["train"]})
        e = {x: i for i, x in enumerate(self.entities)}
        q = {x: i for i, x in enumerate(self.relations)}
        ids = {s: torch.tensor([[e[h], q[r], e[t]] for h, r, t in rows])
               for s, rows in raw.items()}
        self.tails, self.heads = defaultdict(set), defaultdict(set)
        for rows in ids.values():
            for h, r, t in rows.tolist():
                self.tails[h, r].add(t)
                self.heads[r, t].add(h)
        self.train = ids["train"].to(self.device)
        order = torch.randperm(len(ids["valid"]), generator=torch.Generator().manual_seed(0))
        self.valid = ids["valid"][order[:valid_limit]]     # same sample for every run
        self.test_triples = ids["test"]

    @torch.no_grad()
    def rank(self, model, triples, batch=8):
        model.eval()
        everything, ranks = model.ent.weight.unsqueeze(0), []
        for part in triples.split(batch):
            h, r, t = part.to(self.device).unbind(1)
            hv, rv, tv = (x.unsqueeze(1) for x in (model.ent(h), model.rel(r), model.ent(t)))
            rows = part.tolist()
            ranks.append(filtered_ranks(model.score(hv, rv, everything).cpu().numpy(),
                                        [x[2] for x in rows],
                                        [self.tails[x[0], x[1]] for x in rows]))
            ranks.append(filtered_ranks(model.score(everything, rv, tv).cpu().numpy(),
                                        [x[0] for x in rows],
                                        [self.heads[x[1], x[2]] for x in rows]))
        return summarize(np.concatenate(ranks))

    def _train(self, c, epochs, seed):
        torch.manual_seed(seed)
        n = len(self.entities)
        model = KGModel(c["model"], n, len(self.relations), c["dim"]).to(self.device)
        make = torch.optim.Adam if c["optimizer"] == "Adam" else torch.optim.Adagrad
        opt = make(model.parameters(), lr=c["learning_rate"])
        curve = []
        for _ in range(epochs):
            model.train()
            total = 0.0
            for idx in torch.randperm(len(self.train), device=self.device).split(c["batch_size"]):
                h, r, t = self.train[idx].unbind(1)
                hv, rv, tv = (x.unsqueeze(1) for x in (model.ent(h), model.rel(r), model.ent(t)))
                fake = model.ent(torch.randint(n, (len(idx), c["negatives"]), device=self.device))
                pos = model.score(hv, rv, tv)
                # Spoil the tail in half of the batches and the head in the others.
                neg = (model.score(hv, rv, fake) if torch.rand(1).item() < 0.5
                       else model.score(fake, rv, tv))
                if c["loss"] == "softplus":
                    loss = F.softplus(-pos).mean() + F.softplus(neg).mean()
                else:
                    loss = F.relu(1 + neg - pos).mean()
                if c["regularization"]:
                    size = sum((v ** 2).sum(-1).mean() for v in (hv, rv, tv))
                    loss = loss + c["regularization"] * size
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += loss.detach() * len(idx)
            mean_loss = float(total) / len(self.train)
            if mean_loss != mean_loss:
                raise RuntimeError("training loss became NaN")
            curve.append({"epoch": len(curve) + 1, "train_loss": mean_loss})
        return model, curve

    def evaluate(self, config, epochs, seed):
        """Validation MRR. This is what the optimizer tries to raise."""
        try:
            model, curve = self._train(config, epochs, seed)
            return {"score": self.rank(model, self.valid)["mrr"], "history": curve}
        finally:
            if self.device == "cuda":
                torch.cuda.empty_cache()

    def test(self, config, epochs, seed, path):
        """Test MRR and Hits@k for the final winner, and save its model."""
        model, curve = self._train(config, epochs, seed)
        metrics = self.rank(model, self.test_triples)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": "kg", "config": config, "entities": self.entities,
                    "relations": self.relations, "state": model.state_dict()}, path)
        return {"test_metrics": {"MRR": metrics["mrr"], "Hits@1": metrics["hits@1"],
                                 "Hits@10": metrics["hits@10"]}, "final_history": curve}
