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


class _Pairs:
    """Counts positive/negative pairs of one group in the right order, for any ad weights."""

    def __init__(self, y, p):
        self.y = y == 1
        self.rank = np.unique(p, return_inverse=True)[1]

    def count(self, w) -> tuple[float, float]:
        positive = np.bincount(self.rank, w * self.y)
        negative = np.bincount(self.rank, w * ~self.y)
        below = np.cumsum(negative) - negative / 2  # a tie counts half
        return float(positive @ below), float(positive.sum() * negative.sum())


def topic_auc(frame: pd.DataFrame, reference: str | None = None, method: str = "p",
              n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """AUC inside each topic, and over all topics when only ads of one topic are compared.

    ``frame`` has label, page_id, fold, weight, topic and one score column per
    method. Pairs are formed inside a fold and topic, then added up over folds, so
    knowing the topic alone gives 0.5. Intervals resample pages within each fold.
    """
    rng = np.random.default_rng(seed)
    columns = [method] + ([reference] if reference else [])
    folds = []
    for _, part in frame.groupby("fold"):
        codes, pages = pd.factorize(part["page_id"])
        groups = []
        for topic, rows in part.groupby("topic").indices.items():
            y = part["label"].to_numpy()[rows]
            groups.append((topic, rows, [_Pairs(y, part[c].to_numpy()[rows]) for c in columns]))
        folds.append((codes, len(pages), part["weight"].to_numpy(), groups))
    topics = sorted(frame["topic"].unique()) + ["within_topics"]
    where = {t: i for i, t in enumerate(topics)}
    draws = np.empty((n + 1, 2, len(columns), len(topics)))
    for i in range(n + 1):
        good, total = np.zeros(draws.shape[1:]), np.zeros(draws.shape[1:])
        for codes, n_pages, weight, groups in folds:
            times = np.ones(len(codes)) if i == 0 else np.bincount(
                rng.integers(0, n_pages, n_pages), minlength=n_pages)[codes].astype(float)
            for view, w in enumerate((times, times * weight)):
                for topic, rows, pairs in groups:
                    for c, one in enumerate(pairs):
                        right, count = one.count(w[rows])
                        for slot in (where[topic], len(topics) - 1):
                            good[view, c, slot] += right
                            total[view, c, slot] += count
        with np.errstate(invalid="ignore"):
            draws[i] = good / total
    out = pd.DataFrame(index=pd.Index(topics, name="topic"))
    for view, name in enumerate(("auc", "dedup_auc")):
        values = {name: draws[:, view, 0]}
        if reference:
            values[f"{name}_diff"] = draws[:, view, 0] - draws[:, view, 1]
        for column, v in values.items():
            out[column] = v[0]
            out[f"{column}_low"], out[f"{column}_high"] = np.nanpercentile(v[1:], [2.5, 97.5], axis=0)
    return out
