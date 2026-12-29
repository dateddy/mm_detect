#!/usr/bin/env python3
"""Baselines that need no GPU, on the version 2 splits.

    python projects/fb_ads_vn/scripts/run_cpu_baselines.py

Scores that exist are kept. ``summarize_v2.py`` turns them into tables.
"""

import argparse
import sys
import time
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT.parents[1]))

from projects.fb_ads_vn.adapter.score_store import ScoreStore
from projects.fb_ads_vn.adapter.table_v2 import METADATA_FEATURES, N_FOLDS, TEMPORAL, load_v2, split_rows
from projects.fb_ads_vn.adapter.topics_v2 import assign_topics

SPLITS = [f"fold{k}" for k in range(N_FOLDS)] + [TEMPORAL]
WORD = dict(ngram_range=(1, 2), max_features=60000)
CHAR = dict(analyzer="char_wb", ngram_range=(2, 5), max_features=100000)


def tfidf_lr(column, **options):
    def fit(df, train):
        vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2, **options)
        x = vectorizer.fit_transform(df[column].to_numpy()[train])
        model = LogisticRegression(max_iter=2000, class_weight="balanced").fit(x, df["label"].to_numpy()[train])
        return lambda rows: model.predict_proba(vectorizer.transform(df[column].to_numpy()[rows]))[:, 1]
    return fit


def tabular(make):
    def fit(df, train):
        x = df[METADATA_FEATURES].fillna(-1).to_numpy(float)
        model = make().fit(x[train], df["label"].to_numpy()[train])
        return lambda rows: model.predict_proba(x[rows])[:, 1]
    return fit


def topic_only(df, train):
    """Shortcut check: the share of misleading training ads in the ad's topic."""
    topics, y = assign_topics(df), df["label"]
    rate = y.iloc[train].groupby(topics.iloc[train]).mean()
    return lambda rows: topics.iloc[rows].map(rate).fillna(y.iloc[train].mean()).to_numpy()


EXPERTS = {
    "topic_only": topic_only,
    "page_name": tfidf_lr("page_name", **CHAR),
    "text_word": tfidf_lr("text", **WORD),
    "text_char": tfidf_lr("text", **CHAR),
    "meta_gbdt": tabular(lambda: HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1, random_state=0)),
    "meta_rf": tabular(lambda: RandomForestClassifier(
        400, min_samples_leaf=3, n_jobs=-1, random_state=0)),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(PROJECT_ROOT / "data/processed_v2"))
    parser.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS)
    args = parser.parse_args()

    df = load_v2(args.data)
    store = ScoreStore(Path(args.data) / "predictions")
    for split in args.splits:
        started = time.time()
        train, val, test = split_rows(df, split)
        for name, fit in EXPERTS.items():
            if not store.has(name, 0, split):
                predict = fit(df, train)
                store.save(name, 0, split, df["id"], val, test, predict(val), predict(test))
        print(f"{split}: {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
