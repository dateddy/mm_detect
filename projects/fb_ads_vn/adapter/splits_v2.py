"""Leakage-free evaluation splits for the Facebook ads data.

Pages are kept whole, as in v1. In addition, any training ad whose text is a
(near-)copy of a validation or test ad is dropped ("purged"), and likewise any
validation ad that copies a test ad. Purging was chosen over grouping pages and
texts together because agencies run one text on dozens of pages: joining them
produces a single group with almost half of the data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

NEAR_DUPLICATE_COSINE = 0.8


class NearDuplicateIndex:
    """Finds ads whose text is close to any text of another set of ads."""

    def __init__(self, keys: pd.Series, threshold: float = NEAR_DUPLICATE_COSINE):
        self.codes, uniques = pd.factorize(keys)
        self.empty = (keys == "").to_numpy()  # no text means nothing can leak
        self.threshold = threshold
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.matrix = vectorizer.fit_transform(uniques)

    def copies_of(self, rows: np.ndarray, reference: np.ndarray, batch: int = 512) -> np.ndarray:
        """Boolean per entry of ``rows``: near-copy of any ad in ``reference``."""
        row_codes = np.unique(self.codes[rows][~self.empty[rows]])
        ref_codes = np.unique(self.codes[reference][~self.empty[reference]])
        ref = self.matrix[ref_codes].T.tocsr()
        close = set()
        for i in range(0, len(row_codes), batch):
            chunk = row_codes[i : i + batch]
            best = (self.matrix[chunk] @ ref).max(axis=1).toarray().ravel()
            close.update(chunk[best >= self.threshold])
        return np.isin(self.codes[rows], list(close))


def _purge(index: NearDuplicateIndex, train, val, test):
    val = val[~index.copies_of(val, test)]
    train = train[~index.copies_of(train, np.concatenate([val, test]))]
    return train, val, test


def purged_page_folds(df: pd.DataFrame, n_splits: int = 5, seed: int = 0, index=None):
    """Yield (train, val, test) positions. Each ad is tested exactly once."""
    index = index or NearDuplicateIndex(df["text_key"])
    y, pages = df["label"].to_numpy(), df["page_id"].to_numpy()
    folder = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [test for _, test in folder.split(np.zeros(len(y)), y, pages)]
    for k in range(n_splits):
        val_k = (k + 1) % n_splits
        train = np.concatenate([f for j, f in enumerate(folds) if j not in (k, val_k)])
        yield _purge(index, np.sort(train), np.sort(folds[val_k]), np.sort(folds[k]))


def purged_temporal_split(df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15, index=None):
    """Oldest ads train, newest test; later sets keep pages and texts to themselves."""
    index = index or NearDuplicateIndex(df["text_key"])
    start = df["start"]
    val_from, test_from = start.quantile([1 - val_frac - test_frac, 1 - test_frac])
    test = np.flatnonzero(start >= test_from)
    val = np.flatnonzero((start >= val_from) & (start < test_from))
    train = np.flatnonzero(start < val_from)
    pages = df["page_id"].to_numpy()
    val = val[~np.isin(pages[val], pages[test])]
    train = train[~np.isin(pages[train], np.concatenate([pages[val], pages[test]]))]
    return _purge(index, train, val, test)


def purge_by_hash(split: pd.Series, hashes: pd.Series, max_bits: int = 12) -> pd.Series:
    """Purge training (then validation) ads whose picture almost equals a later set's.

    ``split`` holds train / val / test / purged; ``hashes`` holds 256-bit difference
    hashes in hex, "" where there is no picture. Two hashes match when they differ
    in at most ``max_bits`` bits.
    """
    split = split.copy()
    codes, uniques = pd.factorize(hashes)
    real = np.flatnonzero(uniques != "")
    if len(real) == 0:
        return split
    bits = np.zeros((len(uniques), 256), dtype=np.float32)
    bits[real] = [np.unpackbits(np.frombuffer(bytes.fromhex(uniques[i]), dtype=np.uint8)) for i in real]
    signs = bits * 2 - 1  # dot product = 256 - 2 * differing bits

    def copies(rows, reference):
        a = np.intersect1d(codes[rows], real)
        b = np.intersect1d(codes[reference], real)
        if len(a) == 0 or len(b) == 0:
            return np.zeros(len(rows), dtype=bool)
        close = (signs[a] @ signs[b].T).max(axis=1) >= 256 - 2 * max_bits
        return np.isin(codes[rows], a[close])

    for part, later in (("val", ["test"]), ("train", ["val", "test"])):
        rows = np.flatnonzero(split == part)
        split.iloc[rows[copies(rows, np.flatnonzero(split.isin(later)))]] = "purged"
    return split
