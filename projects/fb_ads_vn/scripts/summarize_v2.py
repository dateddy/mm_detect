#!/usr/bin/env python3
"""Compare and combine everything in data/processed_v2/predictions.

    python projects/fb_ads_vn/scripts/summarize_v2.py
    python projects/fb_ads_vn/scripts/summarize_v2.py \
        --combine full=text_bge+image_siglip+meta_rf+vlm_lora --reference meta_rf

Per method: the threshold is tuned on validation, metrics are averaged over folds
and seeds. ``--combine name=a+b`` averages the members' scores after bringing each
to zero mean and unit variance on validation; nothing is fitted on test, and there
are no weights to tune. ``--reference`` is the method the others are compared with
in a paired bootstrap over pages. The tables go to results_v2/ (no ad ids);
``*_by_topic.csv`` holds the AUC inside each topic, where knowing the topic is worth 0.5.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT.parents[1]))

from projects.fb_ads_vn.adapter.evaluation_v2 import (
    METRICS, paired_bootstrap, score, text_weights, topic_auc, tune_threshold)
from projects.fb_ads_vn.adapter.score_store import ScoreStore
from projects.fb_ads_vn.adapter.table_v2 import N_FOLDS, TEMPORAL, load_v2, split_rows
from projects.fb_ads_vn.adapter.topics_v2 import assign_topics


def as_logit(p_val, p_test):
    """Probabilities become logits; scores that already are logits stay."""
    if min(p_val.min(), p_test.min()) >= 0 and max(p_val.max(), p_test.max()) <= 1:
        return tuple(np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))) for p in (p_val, p_test))
    return p_val, p_test


def average(members):
    out = [0.0, 0.0]
    for p_val, p_test in members:
        p_val, p_test = as_logit(p_val, p_test)
        center, spread = p_val.mean(), p_val.std() + 1e-9
        out = [out[0] + (p_val - center) / spread, out[1] + (p_test - center) / spread]
    return out[0] / len(members), out[1] / len(members)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(PROJECT_ROOT / "data/processed_v2"))
    parser.add_argument("--results", default=str(PROJECT_ROOT / "results_v2"))
    parser.add_argument("--split", default="folds", choices=["folds", TEMPORAL])
    parser.add_argument("--combine", nargs="*", default=[], metavar="NAME=A+B")
    parser.add_argument("--reference", default="meta_rf")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    df = load_v2(args.data)
    store = ScoreStore(Path(args.data) / "predictions")
    splits = [f"fold{k}" for k in range(N_FOLDS)] if args.split == "folds" else [TEMPORAL]
    rows = {s: split_rows(df, s) for s in splits}
    y, keys = df["label"].to_numpy(), df["text_key"].to_numpy()

    done = {m: [s for s in store.seeds(m) if all(store.has(m, s, k) for k in splits)] for m in store.methods()}
    incomplete = [m for m, seeds in done.items() if not seeds]
    if incomplete:
        print(f"Left out, not finished on all splits: {', '.join(incomplete)}")
    recipes = {m: [m] for m, seeds in done.items() if seeds}
    for item in args.combine:
        name, members = item.split("=", 1)
        recipes[name] = members.split("+")
        missing = [m for m in recipes[name] if not done.get(m)]
        if missing:
            parser.error(f"{name}: no finished scores for {missing}")
    if args.reference not in recipes:
        parser.error(f"no finished scores for the reference {args.reference}")

    table, frames = [], {}
    for name, members in recipes.items():
        # A member with fewer seeds (a fixed model has one) repeats them.
        for seed in range(max(len(done[m]) for m in members)):
            parts = []
            for split in splits:
                train, val, test = rows[split]
                loaded = [store.load(m, done[m][seed % len(done[m])], split, df["id"], val, test) for m in members]
                p_val, p_test = average(loaded) if len(loaded) > 1 else loaded[0]
                threshold, weight = tune_threshold(y[val], p_val), text_weights(keys[test])
                table.append({"method": name, "seed": seed, "split": split,
                              **score(y[test], p_test, threshold, weight)})
                parts.append(pd.DataFrame({"row": test, "fold": split, "weight": weight, "p": p_test,
                                           "hit": (p_test >= threshold).astype(int)}))
            frames.setdefault(name, []).append(pd.concat(parts, ignore_index=True))

    table = pd.DataFrame(table)
    by_seed = table.groupby(["method", "seed"])[list(METRICS)].mean()
    summary = by_seed.groupby("method").mean()
    summary["seeds"] = by_seed.groupby("method").size()
    for metric in ("f1", "dedup_f1"):
        summary[f"{metric}_sd_folds"] = table.groupby(["method", "split"])[metric].mean().groupby("method").std()
    reference = frames[args.reference][0]
    for name in summary.index.drop(args.reference):
        one = frames[name][0]
        paired = pd.DataFrame({
            "label": y[one["row"]], "page_id": df["page_id"].to_numpy()[one["row"]], "fold": one["fold"],
            "weight": one["weight"], "a": one["p"], "a__hit": one["hit"],
            "b": reference["p"], "b__hit": reference["hit"]})
        for metric, d in paired_bootstrap(paired, "a", "b", args.bootstrap).items():
            for part, value in d.items():
                summary.loc[name, f"{metric}_{part}"] = value
    summary = summary.sort_values("f1", ascending=False).round(4)

    topics, by_topic = assign_topics(df).to_numpy(), []
    for name in summary.index:
        one = frames[name][0]
        rows_ = one["row"].to_numpy()
        frame = pd.DataFrame({"label": y[rows_], "page_id": df["page_id"].to_numpy()[rows_], "fold": one["fold"],
                              "weight": one["weight"], "topic": topics[rows_], "text_key": keys[rows_],
                              "p": one["p"], "reference": reference["p"]})
        values = topic_auc(frame, "reference" if name != args.reference else None, n=args.bootstrap)
        groups = frame.groupby("topic")
        for column, count in (("ads", groups.size()), ("texts", groups["text_key"].nunique()),
                              ("pages", groups["page_id"].nunique()), ("positive_rate", groups["label"].mean())):
            values.insert(0, column, count)
        by_topic.append(values.assign(method=name).reset_index())
    by_topic = pd.concat(by_topic, ignore_index=True).set_index(["method", "topic"]).round(4)

    results = Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(results / f"{args.split}_by_split.csv", index=False)
    summary.to_csv(results / f"{args.split}_summary.csv")
    by_topic.to_csv(results / f"{args.split}_by_topic.csv")

    print(f"\nDifference to {args.reference} with 95% interval (pages resampled, first seed)")
    for name, r in summary.iterrows():
        line = f"{name:28s} F1 {r.f1:.3f}  AUC {r.auc:.3f} | per text F1 {r.dedup_f1:.3f}  AUC {r.dedup_auc:.3f}"
        if name != args.reference:
            line += "".join(f" | {m} {r[m + '_diff']:+.3f} [{r[m + '_low']:+.3f}, {r[m + '_high']:+.3f}]"
                            for m in ("f1", "auc", "dedup_f1", "dedup_auc"))
        print(line)
    print("\nAUC inside each topic (within_topics: only ads of one topic are compared)")
    print(by_topic["auc"].unstack("topic").loc[summary.index].round(3).to_string())


if __name__ == "__main__":
    main()
