"""Builds the version 2 table: one clean row per ad, with features and folds."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

from projects.fb_ads_vn.adapter.splits_v2 import (
    NearDuplicateIndex,
    purged_page_folds,
    purged_temporal_split,
)
from projects.fb_ads_vn.adapter.text_v2 import (
    HISTORY_FEATURES,
    ROW_FEATURES,
    clean_text_v2,
    is_platform_notice,
    page_history_features,
    parse_list_text,
    row_text_features,
    text_key,
)

DELIVERY_FEATURES = [
    "platform_count", "fb_only", "has_ig", "has_an", "has_threads",
    "age_min", "age_max", "g_all", "g_w", "n_loc", "excl_loc",
    "n_lang", "vi", "en", "launch_delay",
]
METADATA_FEATURES = DELIVERY_FEATURES + ROW_FEATURES + HISTORY_FEATURES
N_FOLDS = 5
TEMPORAL = "temporal"


def _as_list(value) -> list:
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError, TypeError):
        return []
    return list(parsed) if isinstance(parsed, (list, tuple)) else []


def _age(values: list, position: int, default: float) -> float:
    if len(values) <= position:
        return np.nan
    return float(re.sub(r"\D", "", str(values[position])) or default)


def delivery_features(df: pd.DataFrame) -> pd.DataFrame:
    """What the advertiser set when the ad was created."""
    platforms = df["publisher_platforms"].map(_as_list)
    ages = df["target_ages"].map(_as_list)
    locations = df["target_locations"].map(_as_list)
    languages = df["languages"].map(_as_list)
    out = pd.DataFrame({
        "platform_count": platforms.map(len),
        "fb_only": platforms.map(lambda x: x == ["facebook"]),
        "has_ig": platforms.map(lambda x: "instagram" in x),
        "has_an": platforms.map(lambda x: "audience_network" in x),
        "has_threads": platforms.map(lambda x: "threads" in x),
        "age_min": ages.map(lambda a: _age(a, 0, 0)),
        "age_max": ages.map(lambda a: _age(a, 1, 65)),
        "g_all": df["target_gender"] == "All",
        "g_w": df["target_gender"] == "Women",
        "n_loc": locations.map(len),
        "excl_loc": locations.map(
            lambda xs: sum(bool(x.get("excluded")) for x in xs if isinstance(x, dict))
        ),
        "n_lang": languages.map(len),
        "vi": languages.map(lambda x: "vi" in x),
        "en": languages.map(lambda x: "en" in x),
        "launch_delay": (df["start"] - df["created"]).dt.days.fillna(0),
    })
    return out.astype(float)[DELIVERY_FEATURES]


def build_table(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw Ad Library rows. Returns the table and counts of what was dropped."""
    df = raw.dropna(subset=["misinformation"]).copy()
    report = {"raw_rows": len(raw), "repaired_id": 0}
    if "ad_snapshot_url" in df:
        # A spreadsheet turned 1042 ids into "1,36168E+15", which matches no picture
        # and makes different ads look the same. The snapshot address still has the id.
        true_id = df["ad_snapshot_url"].str.extract(r"[?&]id=(\d+)")[0].fillna(df["id"])
        report["repaired_id"] = int((true_id != df["id"]).sum())
        df["id"] = true_id
    df = df.drop_duplicates("id")
    report["unlabelled_or_repeated_id"] = len(raw) - len(df)
    df["label"] = df["misinformation"].astype(int)
    df["page_name"] = df["page_name"].fillna("")
    for new, old in (("start", "ad_delivery_start_time"), ("stop", "ad_delivery_stop_time"),
                     ("created", "ad_creation_time")):
        df[new] = pd.to_datetime(df[old], errors="coerce")
    body = df["ad_creative_bodies"].map(parse_list_text)
    title = df["ad_creative_link_titles"].map(parse_list_text)

    notice = body.map(is_platform_notice) | title.map(is_platform_notice)
    report["platform_notice"] = int(notice.sum())
    report["platform_notice_positive"] = int(df.loc[notice, "label"].sum())
    df, body, title = (x[~notice].reset_index(drop=True) for x in (df, body, title))

    df["body"], df["title"] = body.map(clean_text_v2), title.map(clean_text_v2)
    df["text"] = (df["title"] + " . " + df["body"]).str.strip(" .")
    df["text_key"] = df["body"].map(text_key)
    no_body = df["text_key"] == ""
    df.loc[no_body, "text_key"] = df.loc[no_body, "title"].map(text_key)

    features = pd.concat([delivery_features(df), row_text_features(body), page_history_features(df)], axis=1)
    keep = ["id", "page_id", "page_name", "label", "start", "stop", "title", "body", "text", "text_key"]
    table = pd.concat([df[keep], features[METADATA_FEATURES]], axis=1)
    report.update(rows=len(table), positive_rate=round(float(table["label"].mean()), 4),
                  unique_texts=int(table["text_key"].nunique()), pages=int(table["page_id"].nunique()))
    return table, report


def build_splits(table: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """One column per split, holding train / val / test / purged for each ad."""
    index = NearDuplicateIndex(table["text_key"])
    named = {f"fold{k}": s for k, s in enumerate(purged_page_folds(table, N_FOLDS, seed, index))}
    named[TEMPORAL] = purged_temporal_split(table, index=index)
    out = pd.DataFrame("purged", index=table.index, columns=list(named))
    for name, parts in named.items():
        for part, rows in zip(("train", "val", "test"), parts):
            out.iloc[rows, out.columns.get_loc(name)] = part
    return pd.concat([table[["id"]], out], axis=1)


def save_splits(splits: pd.DataFrame, directory: str | Path) -> None:
    """Write splits.csv. Scores made for other splits are set aside, never mixed in."""
    directory = Path(directory)
    target, scores = directory / "splits.csv", directory / "predictions"
    if scores.exists() and target.exists() and not pd.read_csv(target, dtype=str).equals(splits.astype(str)):
        number = 1 + len(list(directory.glob("predictions_old_*")))
        scores.rename(directory / f"predictions_old_{number}")
        print(f"The splits changed: earlier scores moved to predictions_old_{number}")
    splits.to_csv(target, index=False)


def load_v2(directory: str | Path) -> pd.DataFrame:
    """Table and splits written by ``scripts/prepare_data_v2.py``, joined.

    ``image_usable`` is added once ``scripts/prepare_images_v2.py`` has run.
    """
    directory = Path(directory)
    dtypes = {"id": str, "page_id": str}
    table = pd.read_csv(directory / "ads.csv", dtype=dtypes, parse_dates=["start", "stop"], keep_default_na=True)
    for column in ("page_name", "title", "body", "text", "text_key"):
        table[column] = table[column].fillna("")
    splits = pd.read_csv(directory / "splits.csv", dtype={"id": str})
    if not table["id"].equals(splits["id"]):
        raise ValueError("ads.csv and splits.csv list different ads; run prepare_data_v2.py again")
    table = pd.concat([table, splits.drop(columns="id")], axis=1)
    if (directory / "images.csv").exists():
        images = pd.read_csv(directory / "images.csv", dtype={"id": str})
        table["image_usable"] = table["id"].map(images.set_index("id")["image_usable"]).fillna(False).astype(bool)
    return table


def split_rows(table: pd.DataFrame, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return tuple(np.flatnonzero(table[split] == part) for part in ("train", "val", "test"))
