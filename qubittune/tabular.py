"""Any classification CSV: checks it, then turns it into numbers (no PyTorch)."""
import numpy as np
import pandas as pd


def check_csv(frame, target):
    """Raises ValueError with a message a user can act on."""
    if target not in frame.columns:
        raise ValueError(f"There is no column called '{target}'. Columns: "
                         + ", ".join(map(str, frame.columns[:20])))
    if len(frame) < 100:
        raise ValueError("The file needs at least 100 rows.")
    counts = frame[target].value_counts()
    if not 2 <= len(counts) <= 50:
        raise ValueError(f"The target column has {len(counts)} different values; "
                         "it needs 2 to 50 classes.")
    if counts.min() < 10:
        raise ValueError(f"Class '{counts.idxmin()}' has only {counts.min()} rows; "
                         "each class needs at least 10.")
    if frame.shape[1] < 2:
        raise ValueError("The file needs at least one column besides the target.")


def prepare(frame, target, seed):
    """Split 70/15/15 within each class. Everything is learned from training rows."""
    frame = frame.dropna(subset=[target]).drop_duplicates()
    check_csv(frame, target)
    classes = sorted(frame[target].unique(), key=str)
    y = frame[target].map({c: i for i, c in enumerate(classes)}).to_numpy()
    features = frame.drop(columns=target)
    rng, parts = np.random.default_rng(seed), {"train": [], "val": [], "test": []}
    for c in range(len(classes)):
        rows = rng.permutation(np.flatnonzero(y == c))
        a, b = int(0.7 * len(rows)), int(0.85 * len(rows))
        for name, chunk in zip(parts, (rows[:a], rows[a:b], rows[b:])):
            parts[name].extend(chunk)
    fit = features.iloc[parts["train"]]
    numeric = [c for c in fit if pd.api.types.is_numeric_dtype(fit[c])]
    middle = fit[numeric].median().fillna(0)
    mean = fit[numeric].fillna(middle).mean()
    std = fit[numeric].fillna(middle).std().replace(0, 1).fillna(1)
    top = {c: fit[c].astype(str).value_counts().index[:30] for c in fit if c not in numeric}
    out = {"classes": [str(c) for c in classes]}
    for name, rows in parts.items():
        part = features.iloc[rows]
        blocks = [((part[numeric].fillna(middle) - mean) / std).to_numpy(dtype=np.float32)]
        blocks += [(part[c].astype(str).to_numpy()[:, None] == np.array(v)[None, :]).astype(np.float32)
                   for c, v in top.items()]
        out[f"x_{name}"], out[f"y_{name}"] = np.hstack(blocks), y[rows]
    return out
