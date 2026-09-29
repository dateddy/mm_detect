"""Normalized GossipCop table that every source converter must produce.

One row per article, written to ``data/processed/gossipcop.csv``:

    id           str   unique article id (FakeNewsNet id when available)
    label        int   1 = fake, 0 = real
    split        str   train | val | test
    title        str   headline (may be empty only if ``text`` is not)
    text         str   article body, "" when the source has none
    image_file   str   image path relative to the source images dir, "" when missing
    tweet_count  float number of sharing tweets, NaN when the source has no tweet ids
    source       str   converter name, e.g. "fakenewsnet_csv"
    group_id     int   duplicate group (same normalized title or URL); a group never
                       spans two splits

Metadata feature columns are appended later by ``adapter/features.py``.
"""

import pandas as pd

COLUMNS = ["id", "label", "split", "title", "text", "image_file", "tweet_count", "source", "group_id"]
SPLITS = ("train", "val", "test")


def validate(df: pd.DataFrame) -> None:
    """Raise ValueError when ``df`` does not follow the normalized schema."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"normalized GossipCop table is missing columns: {missing}")
    if df["id"].duplicated().any():
        raise ValueError(f"{int(df['id'].duplicated().sum())} duplicate ids")
    if not set(df["label"].unique()) <= {0, 1}:
        raise ValueError(f"labels must be 0/1, got {sorted(df['label'].unique())}")
    if not set(df["split"].unique()) <= set(SPLITS):
        raise ValueError(f"split must be one of {SPLITS}, got {sorted(df['split'].unique())}")
    empty = (df["title"].fillna("").str.strip() == "") & (df["text"].fillna("").str.strip() == "")
    if empty.any():
        raise ValueError(f"{int(empty.sum())} rows have neither title nor text")
    spans = df.groupby("group_id")["split"].nunique()
    if (spans > 1).any():
        raise ValueError(f"{int((spans > 1).sum())} duplicate groups span more than one split")
