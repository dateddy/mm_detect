"""Metadata features for GossipCop, computed from the headline and tweet count.

Ported from the earlier fake_news_clean feature_eng.py with three changes:
- sentiment uses VADER and fails loudly if it is missing (the old code
  silently wrote zeros when neither VADER nor TextBlob was installed);
- the four tweet-JSON features (retweet_ratio, avg_account_age,
  verified_user_ratio and the tweet-derived count) are dropped: the tweet
  JSONs are not available, so they were constant zero;
- tweet_count is log1p-scaled and only kept when the source has tweet ids.

Features are computed on the original (un-lowercased) title so capitals and
punctuation survive.
"""

import numpy as np
import pandas as pd

TITLE_FEATURES = [
    "text_length",
    "title_word_count",
    "caps_word_ratio",
    "punct_ratio",
    "quote_count",
    "lexical_diversity",
    "sentiment_compound",
    "sentiment_magnitude",
]
SOCIAL_FEATURES = ["log_tweet_count"]


def _caps_word_ratio(text: str) -> float:
    words = text.split()
    if not words:
        return 0.0
    return sum(1 for w in words if w.isupper() and len(w) > 1) / len(words)


def _punct_ratio(text: str) -> float:
    return (text.count("!") + text.count("?")) / len(text) if text else 0.0


def _lexical_diversity(text: str) -> float:
    words = text.lower().split()
    return len(set(words)) / len(words) if words else 0.0


def add_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Append feature columns; return the frame and the ordered feature list."""
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    except ImportError as e:
        raise ImportError("vaderSentiment is required: pip install vaderSentiment") from e

    df = df.copy()
    title = df["title"].fillna("").astype(str)
    analyzer = SentimentIntensityAnalyzer()

    df["text_length"] = title.str.len().astype(float)
    df["title_word_count"] = title.str.split().str.len().fillna(0).astype(float)
    df["caps_word_ratio"] = title.map(_caps_word_ratio)
    df["punct_ratio"] = title.map(_punct_ratio)
    df["quote_count"] = (title.str.count('"') + title.str.count("'")).astype(float)
    df["lexical_diversity"] = title.map(_lexical_diversity)
    df["sentiment_compound"] = title.map(lambda t: analyzer.polarity_scores(t)["compound"])
    df["sentiment_magnitude"] = df["sentiment_compound"].abs()

    features = list(TITLE_FEATURES)
    if df["tweet_count"].notna().all():
        df["log_tweet_count"] = np.log1p(df["tweet_count"].astype(float))
        features += SOCIAL_FEATURES
    return df, features
