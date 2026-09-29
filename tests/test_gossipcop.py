"""Unit tests for the GossipCop adapter: grouping, splitting, leakage gate, features, baselines."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from projects.gossipcop.adapter import schema
from projects.gossipcop.adapter.features import TITLE_FEATURES, add_features
from projects.gossipcop.adapter.leakage import assert_mode_allowed, run_checks
from projects.gossipcop.adapter.splits import (
    assign_duplicate_groups,
    drop_conflicting_groups,
    group_stratified_split,
)


def make_table(n: int = 400, seed: int = 0, image_for_fake: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    label = (rng.random(n) < 0.25).astype(int)
    words = ["star", "SHOCK", "wedding", "divorce", "'secret'", "love", "hates", "baby", "\"sources\"", "wins"]

    def title(i, fake):
        body = " ".join(rng.choice(words, size=rng.integers(3, 12)))
        return f"Story {i}: {body} {'rumor!' if fake else 'news'}"

    df = pd.DataFrame({
        "id": [f"gc-{i}" for i in range(n)],
        "label": label,
        "title": [title(i, l) for i, l in enumerate(label)],
        "text": "",
        "news_url": [f"site.com/{i}" for i in range(n)],
        "tweet_count": rng.integers(0, 200, n).astype(float),
        "source": "test",
    })
    has_img = rng.random(n) < 0.5
    if not image_for_fake:
        has_img &= label == 0
    df["image_file"] = np.where(has_img, df["id"] + ".jpg", "")
    return df


def test_duplicate_groups_link_titles_and_urls():
    df = pd.DataFrame({
        "title": ["Big News!", "big news", "Other", "Third", "Fourth"],
        "news_url": ["a.com/1", "b.com/2", "b.com/2", "c.com/3", "d.com/4"],
    })
    groups = assign_duplicate_groups(df, url_col="news_url")
    # rows 0-1 share a title, rows 1-2 share a URL -> one group of three
    assert groups[0] == groups[1] == groups[2]
    assert len({groups[0], groups[3], groups[4]}) == 3


def test_conflicting_groups_are_dropped():
    df = pd.DataFrame({"group_id": [0, 0, 1, 1, 2], "label": [0, 1, 1, 1, 0]})
    kept, n_dropped = drop_conflicting_groups(df)
    assert n_dropped == 2
    assert set(kept["group_id"]) == {1, 2}


def test_group_split_keeps_groups_whole_and_stratifies():
    df = make_table(2000)
    df.loc[10:30, "title"] = "Same headline repeated"
    df["group_id"] = assign_duplicate_groups(df, url_col="news_url")
    df["split"] = group_stratified_split(df, seed=42).values
    assert df.groupby("group_id")["split"].nunique().max() == 1
    shares = df["split"].value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.70, abs=0.03)
    rates = df.groupby("split")["label"].mean()
    assert rates.max() - rates.min() < 0.03


def _prepared(image_for_fake: bool, tmp_path: Path):
    df = make_table(image_for_fake=image_for_fake)
    df["group_id"] = assign_duplicate_groups(df, url_col="news_url")
    df["split"] = group_stratified_split(df, seed=1).values
    for name in df["image_file"]:
        if name:
            (tmp_path / name).write_bytes(name.encode())
    schema.validate(df[schema.COLUMNS])
    df, features = add_features(df)
    return df, features


def test_leakage_gate_blocks_images_when_only_real_articles_have_them(tmp_path):
    df, features = _prepared(image_for_fake=False, tmp_path=tmp_path)
    report = run_checks(df, features, tmp_path)
    assert report["passed"]
    assert not report["image_modalities_allowed"]
    assert_mode_allowed(report, "text_metadata")
    with pytest.raises(RuntimeError, match="image modalities are blocked"):
        assert_mode_allowed(report, "full")


def test_leakage_gate_allows_balanced_images(tmp_path):
    df, features = _prepared(image_for_fake=True, tmp_path=tmp_path)
    report = run_checks(df, features, tmp_path)
    assert report["passed"] and report["image_modalities_allowed"]
    assert_mode_allowed(report, "full")


def test_leakage_gate_fails_on_titles_across_splits(tmp_path):
    df, features = _prepared(image_for_fake=True, tmp_path=tmp_path)
    first_train = df.index[df["split"] == "train"][0]
    first_test = df.index[df["split"] == "test"][0]
    df.loc[first_test, "title"] = df.loc[first_train, "title"]
    report = run_checks(df, features, tmp_path)
    assert not report["passed"]
    assert any("titles appear in more than one split" in f for f in report["failures"])
    with pytest.raises(RuntimeError, match="leakage check failed"):
        assert_mode_allowed(report, "text_only")


def test_features_are_informative_and_not_constant():
    df, features = add_features(make_table())
    assert features == TITLE_FEATURES + ["log_tweet_count"]
    assert df[features].std().min() > 0
    assert df.loc[df["title"].str.contains("rumor!"), "punct_ratio"].gt(0).all()


def test_features_skip_tweet_count_when_unknown():
    df = make_table()
    df["tweet_count"] = np.nan
    _, features = add_features(df)
    assert "log_tweet_count" not in features


@pytest.mark.parametrize("arch,mode", [("TextOnlyBaseline", "text_metadata"), ("MDVT", "full"), ("CBFake", "full")])
def test_baselines_follow_trainer_interface(arch, mode):
    from projects.gossipcop.baselines import build_baseline

    tiny_bert = "hf-internal-testing/tiny-random-BertModel"
    config = {
        "ablation_mode": mode,
        "model": {"architecture": arch, "text_model_name": tiny_bert, "baseline": {"image_pretrained": False}},
        "data": {"estimated_pos_rate": 0.24},
        "metadata_features": ["a", "b", "c"],
    }
    try:
        model = build_baseline(config)
    except OSError as e:  # no network and not cached
        pytest.skip(f"cannot load {tiny_bert}: {e}")

    # Pretrained parts frozen, heads trainable; Phase 2 unfreezes the encoder.
    assert not any(p.requires_grad for p in model.text_encoder.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())
    b = 4
    batch = {
        "input_ids": torch.randint(5, 100, (b, 12)),
        "attention_mask": torch.ones(b, 12, dtype=torch.long),
        "pixel_values": torch.randn(b, 3, 224, 224),
        "metadata": torch.randn(b, 3),
    }
    model.eval()
    out = model(batch)
    assert out["logits"].shape == (b, 1) and out["is_multimodal"] is False
    final_bias = [m for m in model.classifier.modules() if isinstance(m, torch.nn.Linear)][-1].bias
    assert final_bias.item() == pytest.approx(np.log(0.24 / 0.76), abs=1e-5)

    model.unfreeze_encoders(1)
    assert any(p.requires_grad for p in model.text_encoder.parameters())


class _SyntheticMultimodal(torch.utils.data.Dataset):
    def __init__(self, n: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        self.y = (torch.rand(n, generator=g) < 0.3).float()
        self.y[:2] = torch.tensor([0.0, 1.0])  # both classes in every loader batch set
        self.ids = torch.randint(5, 100, (n, 12), generator=g)
        self.img = torch.randn(n, 3, 64, 64, generator=g)
        self.meta = torch.randn(n, 3, generator=g)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {"label": self.y[i], "sample_id": str(i), "missing_image": False,
                "input_ids": self.ids[i], "attention_mask": torch.ones(12, dtype=torch.long),
                "pixel_values": self.img[i], "metadata": self.meta[i]}


@pytest.mark.parametrize("config_name", ["text_only_bert", "mdvt", "cbfake"])
def test_baselines_train_end_to_end_with_shared_trainer(tmp_path, config_name):
    from mmd_core.pipeline import load_project_config, run_experiment
    from projects.gossipcop.baselines import build_baseline

    tiny_bert = "hf-internal-testing/tiny-random-BertModel"
    config = load_project_config(f"configs/baselines/{config_name}.yaml", REPO_ROOT / "projects" / "gossipcop")
    config["model"]["text_model_name"] = tiny_bert
    config["model"]["baseline"]["image_pretrained"] = False
    config["metadata_features"] = ["a", "b", "c"]
    config["paths"]["checkpoint_dir"] = str(tmp_path / "experiments")
    config["data"]["num_workers"] = 0
    config["training"].update(batch_size=4, use_amp=False, freeze_encoder_epochs=1)

    def builder(cfg, tokenizer, transforms):
        tr, va, te = _SyntheticMultimodal(16, 0), _SyntheticMultimodal(16, 1), _SyntheticMultimodal(16, 2)
        return tr, va, te, tr.y.numpy().astype(int)

    try:
        result = run_experiment(config, builder, experiment_name=config_name, device="cpu",
                                dry_run=True, model_builder=build_baseline)
    except OSError as e:
        pytest.skip(f"cannot load {tiny_bert}: {e}")
    assert result["status"] == "success"
    assert 0.0 <= result["test_metrics"]["auc_roc"] <= 1.0
