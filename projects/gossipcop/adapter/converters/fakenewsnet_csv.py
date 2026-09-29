"""Converter for the FakeNewsNet GossipCop CSV release plus a crawled image folder.

Input (``raw_dir``):
    gossipcop_fake.csv, gossipcop_real.csv   columns: id, news_url, title, tweet_ids
    images/<id>.<ext>                         optional crawled images

The CSV release has titles only (no article body). Image availability in the
crawl this project was given is 0% for fake and ~50% for real articles, so
check_leakage.py blocks image modalities for this source.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from projects.gossipcop.adapter.splits import (
    assign_duplicate_groups,
    drop_conflicting_groups,
    group_stratified_split,
)

NAME = "fakenewsnet_csv"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")


def _image_index(images_dir: Path) -> dict:
    if not images_dir.exists():
        return {}
    return {
        p.stem: p.name
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }


def _count_tweets(tweet_ids) -> float:
    if not isinstance(tweet_ids, str) or not tweet_ids.strip():
        return 0.0
    return float(len(tweet_ids.split()))


def convert(raw_dir: str | Path, seed: int = 42, ratios=(0.70, 0.15, 0.15)) -> tuple[pd.DataFrame, dict]:
    """Return the normalized table (see adapter/schema.py) and a conversion report."""
    raw_dir = Path(raw_dir)
    fake = pd.read_csv(raw_dir / "gossipcop_fake.csv").assign(label=1)
    real = pd.read_csv(raw_dir / "gossipcop_real.csv").assign(label=0)
    # Shuffle so row order does not encode the label (the files are per class).
    df = pd.concat([fake, real], ignore_index=True).sample(frac=1.0, random_state=seed)
    df = df.reset_index(drop=True)
    n_raw = len(df)

    images = _image_index(raw_dir / "images")
    df["id"] = df["id"].astype(str)
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = ""
    df["image_file"] = df["id"].map(images).fillna("")
    df["tweet_count"] = df["tweet_ids"].map(_count_tweets)
    df["source"] = NAME

    df["group_id"] = assign_duplicate_groups(df, url_col="news_url")
    n_dup_rows = int(df["group_id"].duplicated(keep=False).sum())
    df, n_conflicting = drop_conflicting_groups(df)
    df = df.reset_index(drop=True)
    df["split"] = group_stratified_split(df, ratios=ratios, seed=seed).values

    report = {
        "source": NAME,
        "raw_rows": n_raw,
        "rows_in_duplicate_groups": n_dup_rows,
        "dropped_conflicting_label_rows": n_conflicting,
        "rows": len(df),
        "images_found": int((df["image_file"] != "").sum()),
        "split_seed": seed,
        "split_ratios": list(ratios),
    }
    cols = ["id", "label", "split", "title", "text", "image_file", "tweet_count", "source", "group_id"]
    return df[cols], report
