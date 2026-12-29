#!/usr/bin/env python3
"""How much of the score comes from copies shared by train and test (no GPU).

    python projects/fb_ads_vn/scripts/split_ladder.py

The same models are trained under protocols that remove one kind of overlap at a
time:

    random          ads dealt to folds at random
    page            no page in two sets
    page_exact      ... and no ad with the same text in two sets
    page_near       ... and no near-copy of a text either (the version 2 folds)
    page_small      page, with training cut at random to the size and label counts
                    of page_near: what is lost by having less data alone
    time            oldest ads train, newest test, nothing else controlled
    time_near       ... and no page or near-copy in two sets (the version 2 temporal split)
    time_small      time, with training cut to the size and label counts of time_near

From ``page`` on, all page protocols test the same ads in the same folds, and so
do the time protocols, so they are compared in a paired bootstrap over pages.
``--partitions`` repeats the fold protocols with other random folds.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT.parents[1]))

from projects.fb_ads_vn.adapter.evaluation_v2 import (
    METRICS, paired_bootstrap, score, text_weights, tune_threshold)
from projects.fb_ads_vn.adapter.score_store import ScoreStore
from projects.fb_ads_vn.adapter.splits_v2 import NearDuplicateIndex, purged_page_folds, purged_temporal_split
from projects.fb_ads_vn.adapter.table_v2 import N_FOLDS, load_v2
from projects.fb_ads_vn.scripts.run_cpu_baselines import EXPERTS
from projects.fb_ads_vn.scripts.summarize_v2 import average

MODELS = ["text_char", "meta_rf", "page_name"]
COMBINED = "cpu_text_meta"
FOLD_PROTOCOLS = ["random", "page", "page_exact", "page_near", "page_small"]
TIME_PROTOCOLS = ["time", "time_near", "time_small"]
PAIRS = [("page_exact", "page"), ("page_near", "page"), ("page_near", "page_small"), ("page_small", "page"),
         ("time_near", "time"), ("time_near", "time_small"), ("time_small", "time")]


def _rotate(folds):
    for k in range(len(folds)):
        v = (k + 1) % len(folds)
        train = np.concatenate([f for j, f in enumerate(folds) if j not in (k, v)])
        yield np.sort(train), np.sort(folds[v]), np.sort(folds[k])


def _drop_exact(keys, train, val, test):
    seen = lambda rows, *others: np.isin(keys[rows], np.concatenate([keys[o] for o in others])) & (keys[rows] != "")
    val = val[~seen(val, test)]
    return train[~seen(train, val, test)], val, test


def _cut(train, like, y, rng):
    """Random part of ``train`` with as many ads of each label as ``like``."""
    parts = [rng.choice(train[y[train] == c], min((y[like] == c).sum(), (y[train] == c).sum()), replace=False)
             for c in (0, 1)]
    return np.sort(np.concatenate(parts))


def protocol_splits(df, partition, index, time_too=True) -> dict:
    """{protocol: {split name: (train, val, test)}} as row positions."""
    y, keys, pages = (df[c].to_numpy() for c in ("label", "text_key", "page_id"))
    rng, empty = np.random.default_rng(partition), np.zeros(len(df))
    shuffled = StratifiedKFold(N_FOLDS, shuffle=True, random_state=partition)
    grouped = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=partition)
    page = list(_rotate([t for _, t in grouped.split(empty, y, pages)]))
    near = list(purged_page_folds(df, N_FOLDS, partition, index))
    folds = {
        "random": list(_rotate([t for _, t in shuffled.split(empty, y)])),
        "page": page,
        "page_exact": [_drop_exact(keys, *s) for s in page],
        "page_near": near,
        "page_small": [(_cut(p[0], n[0], y, rng), p[1], p[2]) for p, n in zip(page, near)],
    }
    out = {name: {f"fold{k}": s for k, s in enumerate(splits)} for name, splits in folds.items()}
    if time_too:
        near = purged_temporal_split(df, index=index)
        test = near[2]
        val_from, test_from = df["start"].quantile([0.70, 0.85])
        val = np.flatnonzero((df["start"] >= val_from) & (df["start"] < test_from))
        train = np.flatnonzero(df["start"] < val_from)
        out |= {"time": {"temporal": (train, val, test)}, "time_near": {"temporal": near},
                "time_small": {"temporal": (_cut(train, near[0], y, rng), val, test)}}
    return out


def overlap(df, train, test) -> dict:
    """Share of test ads whose page or exact text also occurs in training."""
    keys, pages = df["text_key"].to_numpy(), df["page_id"].to_numpy()
    return {"train_ads": len(train), "train_positive": df["label"].to_numpy()[train].mean(),
            "test_page_seen": np.isin(pages[test], pages[train]).mean(),
            "test_text_seen": (np.isin(keys[test], keys[train]) & (keys[test] != "")).mean()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data/processed_v2")
    parser.add_argument("--results", type=Path, default=PROJECT_ROOT / "results_v2")
    parser.add_argument("--partitions", type=int, default=3)
    parser.add_argument("--only", type=int, help="Score this partition and stop, to run several side by side")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    df = load_v2(args.data)
    y, keys = df["label"].to_numpy(), df["text_key"].to_numpy()
    index = NearDuplicateIndex(df["text_key"])
    rows, frames = [], {}
    for partition in range(args.partitions) if args.only is None else [args.only]:
        for protocol, splits in protocol_splits(df, partition, index, time_too=partition == 0).items():
            store = ScoreStore(args.data / "predictions_ladder" / protocol)
            for split, (train, val, test) in splits.items():
                for name in MODELS:
                    if not store.has(name, partition, split):
                        predict = EXPERTS[name](df, train)
                        store.save(name, partition, split, df["id"], val, test, predict(val), predict(test))
                scores = {m: store.load(m, partition, split, df["id"], val, test) for m in MODELS}
                scores[COMBINED] = average([scores["text_char"], scores["meta_rf"]])
                weight = text_weights(keys[test])
                for name, (p_val, p_test) in scores.items():
                    threshold = tune_threshold(y[val], p_val)
                    rows.append({"protocol": protocol, "partition": partition, "split": split, "method": name,
                                 **score(y[test], p_test, threshold, weight), **overlap(df, train, test)})
                    if partition == 0:
                        frames.setdefault((protocol, name), []).append(pd.DataFrame({
                            "label": y[test], "page_id": df["page_id"].to_numpy()[test], "fold": split,
                            "weight": weight, "p": p_test, "hit": (p_test >= threshold).astype(int)}))
            print(f"partition {partition} {protocol} done", flush=True)
    if args.only is not None:
        return

    table = pd.DataFrame(rows)
    numbers = [*METRICS, "train_ads", "train_positive", "test_page_seen", "test_text_seen"]
    by_partition = table.groupby(["protocol", "method", "partition"], sort=False)[numbers].mean()
    summary = by_partition.groupby(["protocol", "method"], sort=False).mean()
    for metric in METRICS:
        summary[f"{metric}_sd"] = by_partition.groupby(["protocol", "method"], sort=False)[metric].std()
    drops = []
    for a, b in PAIRS:
        for name in [*MODELS, COMBINED]:
            left, right = (pd.concat(frames[p, name], ignore_index=True) for p in (a, b))
            paired = left.rename(columns={"p": "a", "hit": "a__hit"}).assign(b=right["p"], b__hit=right["hit"])
            for metric, d in paired_bootstrap(paired, "a", "b", args.bootstrap).items():
                drops.append({"protocol": a, "minus": b, "method": name, "metric": metric, **d})
    args.results.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(args.results / "ladder_summary.csv")
    pd.DataFrame(drops).round(4).to_csv(args.results / "ladder_differences.csv", index=False)
    print(summary.round(3).to_string())
    print(pd.DataFrame(drops).query("metric in ['auc', 'dedup_auc']").round(3).to_string())


if __name__ == "__main__":
    main()
