#!/usr/bin/env python3
"""How much of the GossipCop score survives without copies and known publishers (no GPU).

    python projects/gossipcop/scripts/shortcut_study.py

Counterpart of ``projects/fb_ads_vn/scripts/split_ladder.py``: the same text-only
models are trained under protocols that remove one kind of overlap at a time.

    random        stories dealt to folds at random
    title         no title or URL in two sets (the split of prepare_data.py)
    title_near    ... and no near-copy of a title
    domain        ... and no publisher in two sets
    title_small   title_near, with training cut at random to the size and label
                  counts of domain: what is lost by having less data alone
    time          first tweeted earliest = train, latest = test, no title in two sets
    time_domain   ... and no near-copy or publisher in two sets

The repository's data has headlines only. ``--bodies`` takes a CSV with the columns
id and text (made from the parquet files HF and HR of huggingface.co/datasets/Jinyan1/GossipCop,
the human-written part) and repeats the study on the stories found there, with a
model that reads headline and body. Copies are then looked for in both. Stories carrying both labels are
dropped first. The publisher and the form of the URL are never inputs of a text
model; they are scored apart to show what they give away.
"""

import argparse
import sys
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT.parents[1]))

from projects.fb_ads_vn.adapter.evaluation_v2 import _Pairs, score, tune_threshold
from projects.fb_ads_vn.adapter.score_store import ScoreStore
from projects.fb_ads_vn.adapter.splits_v2 import NearDuplicateIndex
from projects.fb_ads_vn.scripts.run_cpu_baselines import CHAR, WORD, tfidf_lr
from projects.fb_ads_vn.scripts.summarize_v2 import average
from projects.gossipcop.adapter.features import SOCIAL_FEATURES, TITLE_FEATURES, add_features
from projects.gossipcop.adapter.splits import assign_duplicate_groups, drop_conflicting_groups, normalize_title

N_FOLDS = 5
TWITTER_EPOCH_MS = 1288834974657
FOLD_PROTOCOLS = ["random", "title", "title_near", "domain", "title_small"]
TIME_PROTOCOLS = ["time", "time_domain"]
PAIRS = [("title", "random"), ("title_near", "title"), ("domain", "title_near"), ("domain", "title_small"),
         ("title_small", "title_near"), ("time_domain", "time")]
METRICS = ["f1", "auc"]


def publisher(url) -> str:
    """Host name without scheme, port and www/m/amp; "" when there is no URL."""
    if not isinstance(url, str) or not url.strip():
        return ""
    host = urlsplit(url.strip() if "://" in url else f"http://{url.strip()}").netloc.lower().split(":")[0]
    for prefix in ("www.", "m.", "amp."):
        host = host.removeprefix(prefix)
    return host


def first_tweet(ids) -> pd.Timestamp:
    """Time of the earliest tweet, read from its id. Ids from before November 2010 hold no time."""
    ids = [int(t) for t in ids.split()] if isinstance(ids, str) else []
    ids = [t for t in ids if t > 10**12]
    return pd.Timestamp((min(ids) >> 22) + TWITTER_EPOCH_MS, unit="ms") if ids else pd.NaT


BODY_KEY_CHARS = 1000  # enough to recognise an article that was collected twice


class AnyCopy:
    """A story is a copy when its headline or its body is one."""

    def __init__(self, *keys):
        self.indexes = [NearDuplicateIndex(k) for k in keys]

    def copies_of(self, rows, reference):
        return np.logical_or.reduce([i.copies_of(rows, reference) for i in self.indexes])


def load(raw_dir: Path, bodies: Path | None = None) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(raw_dir / f"gossipcop_{name}.csv").assign(label=label)
                    for name, label in (("fake", 1), ("real", 0))], ignore_index=True)
    df["title"] = df["title"].fillna("").astype(str)
    if bodies is not None:
        df = df.merge(pd.read_csv(bodies, usecols=["id", "text"]).rename(columns={"text": "body"}), on="id")
        df["title_body"] = df["title"] + "\n" + df["body"].fillna("")
        df["body_key"] = df["body"].fillna("").map(normalize_title).str[:BODY_KEY_CHARS]
    df["group_id"] = assign_duplicate_groups(df, "news_url", "body" if bodies is not None else None)
    df = drop_conflicting_groups(df)[0].reset_index(drop=True)
    df["text"] = df["title"]
    df["text_key"] = df["title"].map(normalize_title)
    df["domain"] = df["news_url"].map(publisher)
    # A story without a URL is its own publisher when publishers are kept apart.
    df["publisher"] = df["domain"].where(df["domain"] != "", "none-" + df["id"].astype(str))
    df["url_has_scheme"] = df["news_url"].fillna("").str.contains("://").astype(int)
    df["tweet_count"] = df["tweet_ids"].map(lambda t: float(len(t.split())) if isinstance(t, str) else 0.0)
    df["first_tweet"] = df["tweet_ids"].map(first_tweet)
    return add_features(df)[0]


def forest(columns):
    def fit(df, train):
        x = df[columns].to_numpy(float)
        model = RandomForestClassifier(400, min_samples_leaf=3, n_jobs=-1, random_state=0)
        model.fit(x[train], df["label"].to_numpy()[train])
        return lambda rows: model.predict_proba(x[rows])[:, 1]
    return fit


def publisher_rate(df, train):
    """Shortcut check: share of fake training stories of the publisher, pulled towards the mean."""
    y, known = df["label"].iloc[train], df["domain"].iloc[train]
    stats = y.groupby(known).agg(["sum", "size"])
    rate = (stats["sum"] + y.mean()) / (stats["size"] + 1)
    return lambda rows: df["domain"].iloc[rows].map(rate).fillna(y.mean()).to_numpy()


MODELS = {
    "publisher_only": publisher_rate,
    "tweet_count": forest(SOCIAL_FEATURES),
    "title_word": tfidf_lr("text", **WORD),
    "title_char": tfidf_lr("text", **CHAR),
    "meta_rf": forest(TITLE_FEATURES + SOCIAL_FEATURES),
}
BODY_MODEL = "title_body_word"
# Equal weights, as for the ads.
COMBINED = {"cpu_text_meta": ["title_char", "meta_rf"], "cpu_body_meta": [BODY_MODEL, "meta_rf"]}


def _rotate(folds):
    for k in range(len(folds)):
        v = (k + 1) % len(folds)
        yield (np.sort(np.concatenate([f for j, f in enumerate(folds) if j not in (k, v)])),
               np.sort(folds[v]), np.sort(folds[k]))


def _without(shared, train, val, test):
    """Drop from train (and val) what ``shared(rows, reference)`` finds in a later set."""
    val = val[~shared(val, test)]
    return train[~shared(train, np.concatenate([val, test]))], val, test


def _cut(train, like, y, rng):
    parts = [rng.choice(train[y[train] == c], min((y[like] == c).sum(), (y[train] == c).sum()), replace=False)
             for c in (0, 1)]
    return np.sort(np.concatenate(parts))


def protocol_splits(df, partition, index, time_too=True) -> dict:
    y, empty = df["label"].to_numpy(), np.zeros(len(df))
    rng = np.random.default_rng(partition)
    same = lambda column: lambda rows, ref: np.isin(df[column].to_numpy()[rows], df[column].to_numpy()[ref])

    def folds(groups=None):
        if groups is None:
            splitter = StratifiedKFold(N_FOLDS, shuffle=True, random_state=partition).split(empty, y)
        else:
            splitter = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=partition).split(empty, y, df[groups])
        return list(_rotate([test for _, test in splitter]))

    title = folds("group_id")
    near = [_without(index.copies_of, *s) for s in title]
    domain = [_without(index.copies_of, *_without(same("group_id"), *s)) for s in folds("publisher")]
    out = {"random": folds(), "title": title, "title_near": near, "domain": domain,
           "title_small": [(_cut(n[0], d[0], y, rng), n[1], n[2]) for n, d in zip(near, domain)]}
    out = {name: {f"fold{k}": s for k, s in enumerate(splits)} for name, splits in out.items()}
    if time_too:
        when = df["first_tweet"]
        val_from, test_from = when.quantile([0.70, 0.85])
        parts = [np.flatnonzero(m) for m in (when < val_from, (when >= val_from) & (when < test_from),
                                             when >= test_from)]
        parts = _without(same("group_id"), *parts)
        out |= {"time": {"temporal": parts},
                "time_domain": {"temporal": _without(index.copies_of, *_without(same("publisher"), *parts))}}
    return out


def _fold_metrics(parts, times):
    """Mean over folds of F1-macro and AUC, for one weight per story."""
    rows = []
    for y, pairs, hit, story in parts:
        w = times[story]
        f1 = [2 * w[(y == c) & (hit == c)].sum() / max(w[y == c].sum() + w[hit == c].sum(), 1e-12) for c in (0, 1)]
        rows.append([np.mean(f1), np.divide(*pairs.count(w))])
    return np.mean(rows, axis=0)


def compare(parts: dict, publishers, pairs, n=1000, seed=0) -> pd.DataFrame:
    """Differences between protocols or models that need not share folds.

    ``parts[key]`` lists (label, score, decision, story position) per fold. The
    same publishers are drawn for both sides; publishers, not stories, because
    stories of one publisher are not independent.
    """
    rng = np.random.default_rng(seed)
    codes, names = pd.factorize(publishers)
    keys = sorted({k for pair in pairs for k in pair})
    parts = {k: [(y, _Pairs(y, p), hit, story) for y, p, hit, story in parts[k]] for k in keys}
    draws = {k: np.empty((n + 1, len(METRICS))) for k in keys}
    for i in range(n + 1):
        times = np.ones(len(codes)) if i == 0 else np.bincount(
            rng.integers(0, len(names), len(names)), minlength=len(names))[codes].astype(float)
        for k in keys:
            draws[k][i] = _fold_metrics(parts[k], times)
    rows = []
    for a, b in pairs:
        delta = draws[a] - draws[b]
        low, high = np.percentile(delta[1:], [2.5, 97.5], axis=0)
        rows += [{"a": a, "b": b, "metric": m, "diff": delta[0, j], "low": low[j], "high": high[j]}
                 for j, m in enumerate(METRICS)]
    return pd.DataFrame(rows)


def same_publisher_auc(parts, publishers, n=1000, seed=0) -> dict:
    """AUC when only stories of one publisher are compared: knowing the publisher gives 0.5."""
    codes, names = pd.factorize(publishers)
    good, total = np.zeros(len(names)), np.zeros(len(names))
    for y, p, _, story in parts:
        for code, rows in pd.Series(codes[story]).groupby(codes[story]).indices.items():
            right, count = _Pairs(y[rows], p[rows]).count(np.ones(len(rows)))
            good[code] += right
            total[code] += count
    rng = np.random.default_rng(seed)
    times = np.array([np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(n)])
    low, high = np.percentile(times @ good / (times @ total), [2.5, 97.5])
    return {"auc": good.sum() / total.sum(), "low": low, "high": high,
            "publishers": int((total > 0).sum()), "pairs": int(total.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=PROJECT_ROOT / "data/raw/fakenewsnet")
    parser.add_argument("--bodies", type=Path, help="CSV with id and text; use other --scores and --results folders")
    parser.add_argument("--scores", type=Path, default=PROJECT_ROOT / "data/processed_shortcuts")
    parser.add_argument("--results", type=Path, default=PROJECT_ROOT / "results_shortcuts")
    parser.add_argument("--partitions", type=int, default=3)
    parser.add_argument("--only", type=int, help="Score this partition and stop, to run several side by side")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    df = load(args.raw, args.bodies)
    y, domains = df["label"].to_numpy(), df["publisher"].to_numpy()
    if args.bodies is None:
        models, combined, index = MODELS, {"cpu_text_meta": COMBINED["cpu_text_meta"]}, AnyCopy(df["text_key"])
    else:
        models, combined = MODELS | {BODY_MODEL: tfidf_lr("title_body", **WORD)}, COMBINED
        index = AnyCopy(df["text_key"], df["body_key"])
    print(f"{len(df)} stories, {y.mean():.1%} fake, {len(np.unique(domains))} publishers", flush=True)
    rows, parts = [], {}
    for partition in range(args.partitions) if args.only is None else [args.only]:
        for protocol, splits in protocol_splits(df, partition, index, time_too=partition == 0).items():
            store = ScoreStore(args.scores / protocol)
            for split, (train, val, test) in splits.items():
                for name, fit in models.items():
                    if not store.has(name, partition, split):
                        predict = fit(df, train)
                        store.save(name, partition, split, df["id"], val, test, predict(val), predict(test))
                scores = {m: store.load(m, partition, split, df["id"], val, test) for m in models}
                scores |= {name: average([scores[m] for m in members]) for name, members in combined.items()}
                for name, (p_val, p_test) in scores.items():
                    cut = tune_threshold(y[val], p_val)
                    s = score(y[test], p_test, cut, np.ones(len(test)))
                    rows.append({"protocol": protocol, "partition": partition, "method": name,
                                 **{m: s[m] for m in METRICS}, "train_stories": len(train),
                                 "train_fake": y[train].mean(), "test_fake": y[test].mean(),
                                 "test_title_seen": df["text_key"].iloc[test].isin(df["text_key"].iloc[train]).mean(),
                                 "test_publisher_seen": np.isin(domains[test], domains[train]).mean()})
                    if partition == 0:
                        parts.setdefault((protocol, name), []).append(
                            (y[test], p_test, (p_test >= cut).astype(int), test))
            print(f"partition {partition} {protocol} done", flush=True)
    if args.only is not None:
        return

    table = pd.DataFrame(rows).groupby(["protocol", "method", "partition"], sort=False).mean()
    summary = table.groupby(["protocol", "method"], sort=False).mean()
    for m in METRICS:
        summary[f"{m}_sd"] = table.groupby(["protocol", "method"], sort=False)[m].std()

    names = [*models, *combined]
    versus = [("cpu_text_meta", "title_char"), ("cpu_text_meta", "meta_rf")]
    if args.bodies is not None:
        versus += [(BODY_MODEL, "title_word"), ("cpu_body_meta", "cpu_text_meta"), ("cpu_body_meta", BODY_MODEL)]
    pairs = [((a, m), (b, m)) for a, b in PAIRS for m in names]
    pairs += [((p, a), (p, b)) for p in ("title_near", "domain", "time_domain")
              for a, b in versus]
    differences = compare(parts, domains, pairs, args.bootstrap)
    for side in "ab":
        differences[[f"{side}_protocol", f"{side}_method"]] = differences.pop(side).tolist()

    known = np.flatnonzero(df["domain"] != "")
    within = pd.DataFrame([{"method": m, **same_publisher_auc(
        [tuple(v[np.isin(p[3], known)] for v in p) for p in parts["title_near", m]], domains, args.bootstrap)}
        for m in names])
    give_away = pd.DataFrame([
        {"cue": "URL written with http(s)://", "auc": roc_auc_score(y, -df["url_has_scheme"])},
        {"cue": "URL missing", "auc": roc_auc_score(y, df["domain"] == "")}])

    args.results.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(args.results / "ladder_summary.csv")
    differences.round(4).to_csv(args.results / "ladder_differences.csv", index=False)
    within.round(4).to_csv(args.results / "same_publisher_auc.csv", index=False)
    give_away.round(4).to_csv(args.results / "url_cues.csv", index=False)
    print(summary.round(3).to_string())
    for t in (differences, within, give_away):
        print(t.round(3).to_string())


if __name__ == "__main__":
    main()
