"""Text cleaning and text/row features, version 2.

Why a second version (the first one stays in ``preprocessing.py`` so that the
archived runs can still be reproduced):

* Ads that Meta removed carry Meta's own enforcement notice as their "text"
  ("This content was removed because ..."). 669 of the 678 such rows are
  positive, so the text states the label. They must not reach a model.
* v1 computed ``caps_word_ratio`` after lowercasing, so it mostly counted the
  ``__CURRENCY__`` placeholder.
* v1's currency patterns swallowed letters of the next word
  ("5 trong" -> "__CURRENCY__ong") and its repeated-character rule rewrote
  numbers ("1.000" -> "1.00").
* v1 deleted hashtags, which often carry the product or claim.
"""

from __future__ import annotations

import ast
import re
import unicodedata

import numpy as np
import pandas as pd

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
HTML_RE = re.compile(r"</?[a-zA-Z][^>]*>")
MENTION_RE = re.compile(r"(?<!\w)@[\w.]+")
HASHTAG_RE = re.compile(r"#(?=\w)")
REPEATED_LETTER_RE = re.compile(r"([^\W\d_])\1{2,}")
REPEATED_PUNCT_RE = re.compile(r"([!?.,-])\1+")
MONEY_RE = re.compile(
    r"\d[\d.,]*\s*(?:k|nghìn|ngàn|tr|triệu|tỷ|tỉ|đ|₫|vnđ|vnd|usd)(?!\w)|[$€£]\s*\d",
    re.IGNORECASE,
)
PERCENT_RE = re.compile(r"\d\s*%")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[\s.\-]?\d){9}(?!\d)")
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF]")

# Notices the Ad Library shows in place of the creative.
PLATFORM_NOTICE_RE = re.compile(
    r"^\s*(?:"
    r"this ad was run by an account or page we later disabled"
    r"|this (?:ad|content) was removed because it didn['’]t follow"
    r"|this ad ran without a required disclaimer"
    r")",
    re.IGNORECASE,
)

ROW_FEATURES = [
    "text_length",
    "word_count",
    "exclamation_ratio",
    "question_ratio",
    "caps_word_ratio",
    "repeated_punct_count",
    "emoji_count",
    "url_count",
    "hashtag_count",
    "money_count",
    "percent_count",
    "phone_count",
    "digit_ratio",
]


def parse_list_text(value) -> str:
    """Turn the Ad Library's "['a', 'b']" strings into plain text."""
    if not isinstance(value, str):
        return ""
    stripped = value.strip()
    if stripped.startswith("["):
        try:
            items = ast.literal_eval(stripped)
        except (ValueError, SyntaxError):
            return stripped
        if isinstance(items, (list, tuple)):
            return "\n".join(str(x) for x in items if x is not None)
    return stripped


def is_platform_notice(text: str) -> bool:
    """True when the text is Meta's enforcement notice, not the advertiser's."""
    return bool(PLATFORM_NOTICE_RE.match(text or ""))


def clean_text_v2(text: str) -> str:
    """Remove markup only. Case, numbers, prices, emoji and hashtag words stay."""
    text = unicodedata.normalize("NFC", text or "")
    text = URL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub("", text)
    text = REPEATED_LETTER_RE.sub(r"\1\1", text)
    return re.sub(r"\s+", " ", text).strip()


def text_key(text: str) -> str:
    """Key under which two ads count as the same text."""
    return " ".join(re.findall(r"\w+", clean_text_v2(text).lower()))


def row_text_features(raw_text: pd.Series) -> pd.DataFrame:
    """Style features, all computed on the raw text."""

    def one(text: str) -> dict:
        words = text.split()
        letters = ["".join(c for c in w if c.isalpha()) for w in words]
        n_chars, n_words = max(len(text), 1), max(len(words), 1)
        return {
            "text_length": len(text),
            "word_count": len(words),
            "exclamation_ratio": text.count("!") / n_chars,
            "question_ratio": text.count("?") / n_chars,
            "caps_word_ratio": sum(len(w) > 1 and w.isupper() for w in letters) / n_words,
            "repeated_punct_count": len(REPEATED_PUNCT_RE.findall(text)),
            "emoji_count": len(EMOJI_RE.findall(text)),
            "url_count": len(URL_RE.findall(text)),
            "hashtag_count": len(HASHTAG_RE.findall(text)),
            "money_count": len(MONEY_RE.findall(text)),
            "percent_count": len(PERCENT_RE.findall(text)),
            "phone_count": len(PHONE_RE.findall(text)),
            "digit_ratio": sum(c.isdigit() for c in text) / n_chars,
        }

    return pd.DataFrame([one(t) for t in raw_text], index=raw_text.index, columns=ROW_FEATURES)


HISTORY_FEATURES = [
    "page_prior_ads",
    "page_prior_ads_7d",
    "page_age_days",
    "page_prior_same_text_ratio",
    "page_prior_mean_duration",
]


def page_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """What was already visible about the page on the day before each ad started.

    v1 looked page statistics up in the training split, so every val/test page
    got one and the same median. These use the page's own earlier ads and no
    label, so they are defined for unseen pages. A first ad gets zeros.

    Needs ``page_id``, ``start`` and ``stop`` (datetimes) and ``text_key``.
    """
    out = pd.DataFrame(0.0, index=df.index, columns=HISTORY_FEATURES)
    day = np.timedelta64(1, "D")
    for _, page in df.groupby("page_id", sort=False):
        start = page["start"].to_numpy("datetime64[ns]")
        stop = page["stop"].to_numpy("datetime64[ns]")
        keys = page["text_key"].to_numpy()
        for i, idx in enumerate(page.index):
            prior = start < start[i]
            n = int(prior.sum())
            if n == 0:
                continue
            ended = prior & (stop < start[i])  # False for NaT
            out.loc[idx] = [
                n,
                int((prior & (start >= start[i] - 7 * day)).sum()),
                (start[i] - start[prior].min()) / day,
                float((keys[prior] == keys[i]).mean()),
                float(((stop[ended] - start[ended]) / day).mean()) if ended.any() else 0.0,
            ]
    return out
