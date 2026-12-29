"""Duplicate grouping and group-aware stratified splitting."""

import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def normalize_title(title: str) -> str:
    title = re.sub(r"[^a-z0-9 ]", "", str(title).lower())
    return " ".join(title.split())


def assign_duplicate_groups(df: pd.DataFrame, url_col: str | None = None, body_col: str | None = None) -> pd.Series:
    """
    Connected components over "same normalized title", "same URL" and "same body" links.

    Rows sharing a title or a URL end up in one group so a split never sees
    the same article on both sides.
    """
    parent = list(range(len(df)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union_by(keys: pd.Series) -> None:
        first = {}
        for i, key in enumerate(keys):
            if not key:
                continue
            if key in first:
                a, b = find(i), find(first[key])
                if a != b:
                    parent[a] = b
            else:
                first[key] = i

    union_by(df["title"].fillna("").map(normalize_title).tolist())
    if url_col is not None:
        union_by(df[url_col].fillna("").str.strip().str.lower().tolist())

    if body_col is not None:
        union_by(df[body_col].fillna("").map(normalize_title).tolist())

    roots = [find(i) for i in range(len(df))]
    _, group_ids = np.unique(roots, return_inverse=True)
    return pd.Series(group_ids, index=df.index, name="group_id")


def drop_conflicting_groups(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove duplicate groups whose rows carry both labels (identical input, opposite label)."""
    n_labels = df.groupby("group_id")["label"].transform("nunique")
    conflicting = n_labels > 1
    return df.loc[~conflicting].copy(), int(conflicting.sum())


def group_stratified_split(
    df: pd.DataFrame, ratios=(0.70, 0.15, 0.15), seed: int = 42
) -> pd.Series:
    """
    Assign train/val/test so that groups stay whole and label ratios match.

    Uses StratifiedGroupKFold with 20 folds and gives each split the number of
    folds closest to its ratio (0.70/0.15/0.15 -> 14/3/3 folds).
    """
    n_folds = 20
    fold_counts = np.round(np.array(ratios) * n_folds).astype(int)
    fold_counts[0] = n_folds - fold_counts[1:].sum()

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_of = np.empty(len(df), dtype=int)
    for fold, (_, idx) in enumerate(sgkf.split(df, df["label"], df["group_id"])):
        fold_of[idx] = fold

    names = np.array(["train"] * fold_counts[0] + ["val"] * fold_counts[1] + ["test"] * fold_counts[2])
    return pd.Series(names[fold_of], index=df.index, name="split")
