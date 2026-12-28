"""Metrics and paired comparison for the version 2 splits.

Every ad is tested once over the five folds. Two views are reported:

* per ad: what a moderator meets, dominated by texts that run hundreds of times;
* per text ("dedup"): each distinct text of a test fold counts once, which shows
  whether a model learned more than the most repeated campaigns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

METRICS = ("f1", "auc", "dedup_f1", "dedup_auc")


def text_weights(keys) -> np.ndarray:
    """1 / number of ads with the same text. Ads without text count as one each."""
    keys = pd.Series(np.asarray(keys))
    counts = keys.map(keys.value_counts()).to_numpy(float)
    counts[(keys == "").to_numpy()] = 1.0
    return 1.0 / counts


def tune_threshold(y, p) -> float:
    grid = np.unique(np.quantile(p, np.linspace(0.02, 0.98, 97)))
    return float(grid[np.argmax([f1_score(y, p >= t, average="macro") for t in grid])])


def score(y, p, threshold, weights) -> dict:
    return {
        "f1": f1_score(y, p >= threshold, average="macro"),
        "auc": roc_auc_score(y, p),
        "dedup_f1": f1_score(y, p >= threshold, average="macro", sample_weight=weights),
        "dedup_auc": roc_auc_score(y, p, sample_weight=weights),
    }


def _macro_f1(y, hit, w) -> float:
    total = 0.0
    for c in (0, 1):
        tp = w[(y == c) & (hit == c)].sum()
        total += 2 * tp / max(w[y == c].sum() + w[hit == c].sum(), 1e-12)
    return total / 2


def paired_bootstrap(frame: pd.DataFrame, a: str, b: str, n: int = 1000, seed: int = 0) -> dict:
    """Difference a - b, resampling whole pages within each fold.

    ``frame`` has label, page_id, fold, weight and, for each method m,
    ``m`` (score) and ``m__hit`` (thresholded). Pages, not ads, are resampled
    because ads of one page are not independent.
    """
    rng = np.random.default_rng(seed)
    folds = []
    for _, part in frame.groupby("fold"):
        codes, pages = pd.factorize(part["page_id"])
        folds.append((part["label"].to_numpy(), part["weight"].to_numpy(), codes, len(pages),
                      {m: (part[m].to_numpy(), part[f"{m}__hit"].to_numpy(int)) for m in (a, b)}))
    draws = []
    for i in range(n + 1):
        rows = []
        for y, weight, codes, n_pages, methods in folds:
            times = np.ones(len(y)) if i == 0 else np.bincount(
                rng.integers(0, n_pages, n_pages), minlength=n_pages)[codes].astype(float)
            values = []
            for m in (a, b):
                p, hit = methods[m]
                w = times * weight
                values.append([_macro_f1(y, hit, times), roc_auc_score(y, p, sample_weight=times),
                               _macro_f1(y, hit, w), roc_auc_score(y, p, sample_weight=w)])
            rows.append(np.subtract(*values))
        draws.append(np.mean(rows, axis=0))
    point, draws = draws[0], np.array(draws[1:])
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return {m: {"diff": float(point[j]), "low": float(low[j]), "high": float(high[j])}
            for j, m in enumerate(METRICS)}
