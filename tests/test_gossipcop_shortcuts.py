import numpy as np
import pandas as pd
import pytest

from projects.gossipcop.adapter.splits import assign_duplicate_groups
from projects.gossipcop.scripts import shortcut_study as study


def test_publisher_and_first_tweet():
    assert study.publisher("https://www.people.com:80/a") == study.publisher("people.com/b") == "people.com"
    assert study.publisher(None) == study.publisher(" ") == ""
    tweet = (1_500_000_000_000 - study.TWITTER_EPOCH_MS) << 22  # 14 July 2017
    assert study.first_tweet(f"{tweet + 10**15} {tweet}") == pd.Timestamp("2017-07-14 02:40:00")
    assert pd.isna(study.first_tweet(None))


@pytest.fixture
def stories():
    rng = np.random.default_rng(0)
    words = np.array("star wedding baby split secret award movie tour song house dress lawyer".split())
    n = 600
    titles = [" ".join(rng.choice(words, 6)) + f" {rng.integers(10**6)}" for _ in range(n)]
    titles[1::20] = titles[0::20]
    df = pd.DataFrame({"title": titles, "label": np.repeat(rng.integers(0, 2, n // 20), 20)})
    df["text_key"], df["group_id"] = df["title"], pd.factorize(df["title"])[0]
    df["publisher"] = [f"p{i}" for i in rng.integers(0, 60, n)]
    df["first_tweet"] = pd.Timestamp("2018-01-01") + pd.to_timedelta(rng.permutation(n), unit="D")
    return df


def test_protocols_remove_what_they_promise(stories):
    splits = study.protocol_splits(stories, 0, study.AnyCopy(stories["text_key"]))
    assert set(splits) == {*study.FOLD_PROTOCOLS, *study.TIME_PROTOCOLS}

    def shared(protocol, column):
        values = stories[column].to_numpy()
        return sum(np.isin(values[te], values[np.concatenate([tr, va])]).sum()
                   for tr, va, te in splits[protocol].values())

    assert shared("random", "group_id") > 0
    for protocol in ("title", "title_near", "domain", "title_small", "time", "time_domain"):
        assert shared(protocol, "group_id") == 0
    assert shared("title_near", "publisher") > 0
    assert shared("domain", "publisher") == shared("time_domain", "publisher") == 0
    for protocol in study.FOLD_PROTOCOLS:  # every story is tested once
        assert sorted(np.concatenate([s[2] for s in splits[protocol].values()])) == list(range(len(stories)))


def test_same_publisher_auc_ignores_the_publisher():
    publishers = np.repeat(["a", "b"], 100)
    y = np.r_[np.tile([1, 1, 1, 0], 25), np.tile([1, 0, 0, 0], 25)]
    story = np.arange(200)
    by_publisher, perfect = (publishers == "a").astype(float), y + 0.0
    auc = lambda p: study.same_publisher_auc([(y, p, y, story)], publishers, n=20)["auc"]
    assert auc(by_publisher) == 0.5 and auc(perfect) == 1


def test_same_body_joins_a_group_and_counts_as_a_copy():
    df = pd.DataFrame({"title": ["a", "b", "c"], "news_url": ["u", "v", "w"], "body": ["One text.", "one text", ""]})
    group = assign_duplicate_groups(df, "news_url", "body")
    assert group[0] == group[1] != group[2]
    index = study.AnyCopy(df["title"], df["body"].str.lower().str.strip("."))
    assert index.copies_of(np.array([1, 2]), np.array([0])).tolist() == [True, False]


def test_compare_matches_a_direct_auc():
    rng = np.random.default_rng(1)
    y, p, q = rng.integers(0, 2, 80), rng.random(80).round(1), rng.random(80)
    story, hit = np.arange(80), rng.integers(0, 2, 80)
    out = study.compare({"p": [(y, p, hit, story)], "q": [(y, q, hit, story)]}, np.arange(80) // 4, [("p", "q")], n=20)
    auc = out.set_index("metric").loc["auc"]
    assert auc["diff"] == pytest.approx(study.roc_auc_score(y, p) - study.roc_auc_score(y, q))
    assert auc["low"] < auc["high"]
