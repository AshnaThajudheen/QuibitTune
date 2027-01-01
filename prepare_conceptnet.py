"""ConceptNet 5.7 assertions (.csv.gz) -> train/valid/test triples + stats.json

python prepare_conceptnet.py conceptnet-assertions-5.7.0.csv.gz data/conceptnet
"""
import argparse
import csv
import gzip
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

# RelatedTo and Synonym are left out: vague or symmetric, they swamp the rest.
RELATIONS = ["IsA", "UsedFor", "CapableOf", "AtLocation", "HasProperty", "PartOf",
             "Causes", "HasPrerequisite", "MadeOf", "HasSubevent"]


def read(path, min_weight):
    triples = set()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        for row in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            _, rel, head, tail, meta = row
            rel = rel.removeprefix("/r/")
            if rel not in RELATIONS:
                continue
            if not (head.startswith("/c/en/") and tail.startswith("/c/en/")):
                continue
            if json.loads(meta)["weight"] < min_weight:
                continue
            h, t = head.split("/")[3], tail.split("/")[3]   # drops word-sense tags
            if h != t:
                triples.add((h, rel, t))
    return triples


def k_core(triples, k):
    """Drop entities in fewer than k triples, until none are left to drop."""
    while True:
        deg = Counter(e for h, _, t in triples for e in (h, t))
        kept = {x for x in triples if deg[x[0]] >= k and deg[x[2]] >= k}
        if len(kept) == len(triples):
            return kept
        triples = kept


def split(triples, frac, seed):
    """All triples of one entity pair go to the same split (no leakage), and every
    entity and relation in valid/test also appears in train."""
    pairs = defaultdict(list)
    for x in sorted(triples):
        pairs[tuple(sorted((x[0], x[2])))].append(x)
    groups = list(pairs.values())
    random.Random(seed).shuffle(groups)
    left = Counter(v for g in groups for h, r, t in g for v in (h, t, "r:" + r))
    want, train, held = 2 * frac * len(triples), [], []
    for g in groups:
        use = Counter(v for h, r, t in g for v in (h, t, "r:" + r))
        if len(held) < want and all(left[v] - n >= 1 for v, n in use.items()):
            left -= use
            held += g
        else:
            train += g
    # Keep pair groups whole when dividing held-out data into valid and test.
    valid, test, last, target = [], [], None, None
    for x in held:
        pair = tuple(sorted((x[0], x[2])))
        if pair != last:
            target = valid if len(valid) <= len(test) else test
            last = pair
        target.append(x)
    return train, valid, test


def main():
    a = argparse.ArgumentParser()
    a.add_argument("source")
    a.add_argument("out")
    a.add_argument("--min-weight", type=float, default=1.0)
    a.add_argument("--k", type=int, default=5)
    a.add_argument("--frac", type=float, default=0.1, help="share for valid, and for test")
    a.add_argument("--seed", type=int, default=0)
    a = a.parse_args()
    triples = k_core(read(a.source, a.min_weight), a.k)
    if not triples:
        raise SystemExit("No triples left: lower --k or --min-weight")
    parts = dict(zip(("train", "valid", "test"), split(triples, a.frac, a.seed)))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in parts.items():
        (out / f"{name}.tsv").write_text(
            "".join("\t".join(x) + "\n" for x in rows), encoding="utf-8")
    stats = {"settings": vars(a), "triples": len(triples),
             "entities": len({e for h, _, t in triples for e in (h, t)}),
             "splits": {n: len(r) for n, r in parts.items()},
             "relations": Counter(r for _, r, _ in triples).most_common()}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
