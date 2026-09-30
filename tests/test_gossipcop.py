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


TINY_BERT = "hf-internal-testing/tiny-random-BertModel"
# Small timm backbones with the same block layout as the configured ones (no download).
TEST_BASELINE_CFG = {"image_pretrained": False, "image_backbone": "swin_tiny_patch4_window7_224"}


@pytest.mark.parametrize("arch,mode", [("TextOnlyBaseline", "text_metadata"), ("TextCNN", "text_only"),
                                       ("MDVT", "text_image"), ("CBFake", "text_image")])
def test_baselines_follow_trainer_interface(arch, mode):
    from projects.gossipcop.baselines import build_baseline

    config = {
        "ablation_mode": mode,
        "model": {"architecture": arch, "text_model_name": TINY_BERT, "baseline": dict(TEST_BASELINE_CFG)},
        "data": {"estimated_pos_rate": 0.24},
        "metadata_features": ["a", "b", "c"],
    }
    try:
        model = build_baseline(config)
    except OSError as e:  # no network and not cached
        pytest.skip(f"cannot load {TINY_BERT}: {e}")

    # Pretrained parts frozen, heads trainable; Phase 2 unfreezes the encoder.
    if model.text_encoder is not None:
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
    for enc in (model.text_encoder, model.image_encoder):
        if enc is not None:
            assert any(p.requires_grad for p in enc.parameters())


def test_capsule_routing_matches_sabour_procedure():
    from projects.gossipcop.baselines.models import RoutingCapsules, squash

    torch.manual_seed(0)
    s = torch.randn(5, 7, 16) * 3
    assert (squash(s).norm(dim=-1) < 1).all()
    # squash keeps direction and maps |s| to |s|^2 / (1 + |s|^2)
    n = s.norm(dim=-1)
    assert torch.allclose(squash(s).norm(dim=-1), n ** 2 / (1 + n ** 2), atol=1e-5)

    caps = RoutingCapsules(in_caps=6, in_dim=8, out_caps=3, out_dim=4, iterations=3)
    u = torch.randn(2, 6, 8)
    u_hat = torch.einsum("ijdk,bik->bijd", caps.W[0], u)
    # Procedure 1 written out: b=0; c=softmax_j(b); v=squash(sum_i c u_hat); b += u_hat . v
    b = torch.zeros(2, 6, 3)
    for r in range(3):
        c = torch.softmax(b, dim=2)
        v = squash((c[..., None] * u_hat).sum(1))
        b = b + (u_hat * v[:, None]).sum(-1)
    assert torch.allclose(caps(u), v, atol=1e-5)


def test_capsnet_matches_cbfake_table9():
    from projects.gossipcop.baselines.models import CapsNet

    net = CapsNet()  # defaults = Table 9
    assert (net.conv1.in_channels, net.conv1.out_channels, net.conv1.kernel_size) == (1, 256, (9, 9))
    assert net.primary.out_channels == 32 * 8 and net.primary.kernel_size == (9, 9) and net.primary.stride == (2, 2)
    # 28 -> 20 -> 6x6 grid: 32*6*6 = 1152 routes of 8D -> 2 class capsules of 16D
    assert net.routing.W.shape == (1, 32 * 6 * 6, 2, 16, 8)
    out = net(torch.randn(2, 3, 224, 224))  # RGB 224 -> grayscale 28 internally
    assert out.shape == (2, 2, 16) and net.out_dim == 32
    assert (out.norm(dim=-1) < 1).all()     # squashed capsules


def test_margin_loss_matches_eq8():
    from projects.gossipcop.baselines.models import margin_loss

    caps = torch.zeros(1, 2, 16)
    caps[0, 0, 0], caps[0, 1, 0] = 0.95, 0.5   # |v_0| = 0.95, |v_1| = 0.5
    # true class 1: max(0, 0.9 - 0.5)^2 + 0.5 * max(0, 0.95 - 0.1)^2
    assert margin_loss(caps, torch.tensor([1.0])).item() == pytest.approx(0.4 ** 2 + 0.5 * 0.85 ** 2)
    # true class 0: 0 + 0.5 * (0.5 - 0.1)^2
    assert margin_loss(caps, torch.tensor([0.0])).item() == pytest.approx(0.5 * 0.4 ** 2)


def test_cbfake_matches_paper():
    model = _official_port("CBFake")
    t = model.text_proj
    assert t[0].p == 0.2 and (t[1].out_features, t[3].out_features) == (768, 32)
    assert model.classifier[0].in_features == 32  # 50-50 average keeps 32 dims
    b = _batch()
    model.eval()
    out = model(b)
    assert out["logits"].shape == (2, 1) and "model_loss" not in out  # no label -> no margin loss
    b["label"] = torch.tensor([0.0, 1.0])
    captured = {}
    model.classifier.register_forward_hook(lambda m, i, o: captured.setdefault("x", i[0]))
    out = model(b)
    assert out["model_loss"].item() > 0
    caps = model.image_proj(b["pixel_values"]).flatten(1)
    ref = 0.5 * model.text_proj(model._text(b)) + 0.5 * caps
    assert torch.allclose(captured["x"], ref, atol=1e-5)


def test_text_cnn_matches_kim_2014():
    from projects.gossipcop.baselines import build_baseline

    config = {"ablation_mode": "text_only", "model": {"architecture": "TextCNN", "text_model_name": TINY_BERT},
              "data": {"estimated_pos_rate": 0.24}}
    try:
        model = build_baseline(config)
    except OSError as e:
        pytest.skip(f"cannot load {TINY_BERT}: {e}")
    emb = model.text_proj["embedding"]
    vocab = emb.num_embeddings
    # 300-d embeddings; 100 maps for windows 3,4,5; dropout 0.5 -> Linear(300, 1)
    expected = vocab * 300 + sum(300 * 100 * w + 100 for w in (3, 4, 5)) + 300 + 1
    assert sum(p.numel() for p in model.parameters()) == expected
    assert emb.weight[emb.padding_idx].abs().sum() == 0
    assert emb.weight.abs().max() <= 0.25
    assert model.classifier[0].p == 0.5
    out = model({"input_ids": torch.randint(5, 100, (3, 2)), "attention_mask": torch.ones(3, 2)})
    assert out["logits"].shape == (3, 1)  # inputs shorter than the widest window are padded


@pytest.mark.parametrize("fusion", ["max", "avg", "add", "concat"])
def test_mdvt_fusion(fusion):
    from projects.gossipcop.baselines import build_baseline

    config = {"ablation_mode": "text_image",
              "model": {"architecture": "MDVT", "text_model_name": TINY_BERT,
                        "baseline": {**TEST_BASELINE_CFG, "fusion_method": fusion, "fusion_dim": 8}},
              "data": {"estimated_pos_rate": 0.24}}
    try:
        model = build_baseline(config)
    except OSError as e:
        pytest.skip(f"cannot load {TINY_BERT}: {e}")
    assert model.metadata_encoder is None  # the paper has no metadata branch
    assert model.classifier[0].in_features == (16 if fusion == "concat" else 8)
    captured = {}
    model.classifier.register_forward_hook(lambda m, i, o: captured.setdefault("x", i[0]))
    model.eval()
    batch = {"input_ids": torch.randint(5, 100, (2, 6)), "attention_mask": torch.ones(2, 6, dtype=torch.long),
             "pixel_values": torch.randn(2, 3, 224, 224)}
    model(batch)
    t = model.text_proj(model._text(batch))                              # r_t = W_tf r_TE (no activation)
    v = model.image_proj(model.image_encoder(batch["pixel_values"]))     # r_v = ReLU(W_vf r_IE)
    assert isinstance(model.text_proj, torch.nn.Linear) and (v >= 0).all()
    ref = {"max": torch.maximum(v, t), "avg": (v + t) / 2, "add": v + t, "concat": torch.cat([v, t], 1)}[fusion]
    assert torch.allclose(captured["x"], ref, atol=1e-5)
    # detector: two fully connected layers
    assert sum(isinstance(m, torch.nn.Linear) for m in model.classifier) == 2


def test_vgg19_reads_the_layer_each_paper_uses():
    from projects.gossipcop.baselines.models import VGG19Features

    x = torch.randn(1, 3, 224, 224)
    for layer, dim in (("conv", 25088), ("fc7", 4096), ("logits", 1000)):
        enc = VGG19Features(layer, pretrained=False)
        assert enc(x).shape == (1, dim)
        assert not any(p.requires_grad for p in enc.parameters())
        enc.train()
        assert not enc.training  # frozen extractor: VGG dropout never active
    # fc7 = [fc6, relu, dropout, fc7, relu]
    assert [type(m).__name__ for m in VGG19Features("fc7", pretrained=False).head] == \
        ["Linear", "ReLU", "Dropout", "Linear", "ReLU"]


def _official_port(arch: str):
    from projects.gossipcop.baselines import build_baseline

    config = {"ablation_mode": "text_image",
              "model": {"architecture": arch, "text_model_name": TINY_BERT, "baseline": {"image_pretrained": False}},
              "data": {"estimated_pos_rate": 0.24}}
    try:
        return build_baseline(config)
    except OSError as e:
        pytest.skip(f"cannot load {TINY_BERT}: {e}")


def _batch(b=2, length=10):
    return {"input_ids": torch.randint(5, 100, (b, length)), "attention_mask": torch.ones(b, length, dtype=torch.long),
            "pixel_values": torch.randn(b, 3, 224, 224)}


def _n(module):
    return sum(p.numel() for p in module.parameters())


def test_spotfake_matches_official_notebook():
    model = _official_port("SpotFake")
    h = model.text_encoder.output_dim
    # Dense 768 relu, Dropout .4, Dense 32 relu | Dense 2742 relu, Dropout .4, Dense 32 relu
    assert _n(model.text_proj) == (h * 768 + 768) + (768 * 32 + 32)
    assert _n(model.image_proj) == (25088 * 2742 + 2742) + (2742 * 32 + 32)
    # Dropout .4, Dense 35 relu, Dropout .4, Dense 1
    assert _n(model.classifier) == (64 * 35 + 35) + (35 + 1)
    assert [m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)].count(0.4) == 4
    model.unfreeze_encoders(4)  # bert_trainable=False, VGG frozen: Phase 2 changes nothing
    assert not any(p.requires_grad for p in model.text_encoder.parameters())
    assert not any(p.requires_grad for p in model.image_encoder.parameters())
    assert model(_batch())["logits"].shape == (2, 1)


def test_eann_matches_official_cnn_fusion():
    model = _official_port("EANN")
    convs = model.text_proj["convs"]
    assert [c.kernel_size for c in convs] == [(1, 32), (2, 32), (3, 32), (4, 32)]
    assert all(c.out_channels == 20 for c in convs)
    assert model.text_proj["fc1"].in_features == 80 and model.text_proj["fc1"].out_features == 32
    assert model.image_proj.in_features == 1000  # vgg19(image) = ImageNet logits
    assert model.classifier.in_features == 64
    # masked tokens contribute nothing: changing them leaves the output unchanged
    model.eval()
    b = _batch(length=12)
    b["attention_mask"][:, 8:] = 0
    out1 = model(b)["logits"]
    b["input_ids"][:, 8:] = 7
    assert torch.allclose(out1, model(b)["logits"])


def test_mvae_objective_matches_official_keras_model():
    model = _official_port("MVAE")
    t = model.text_proj
    assert t["lstm1"].bidirectional and t["lstm1"].hidden_size == 32 and t["lstm2"].hidden_size == 32
    assert model.image_proj["fc1"].in_features == 4096 and model.image_proj["dec_out"].out_features == 4096
    assert t["dec_out"].out_features == model.vocab_size
    assert [m.out_features for m in model.classifier if isinstance(m, torch.nn.Linear)] == [64, 32, 1]

    b = _batch()
    model.eval()
    out = model(b)
    assert out["logits"].shape == (2, 1) and out["model_loss"].ndim == 0
    # the L2 term is lambda * sum(W^2) over the regularized kernels
    l2 = model._l2().item()
    with torch.no_grad():
        model.image_proj["fc1"].weight.mul_(2)
    w = model.image_proj["fc1"].weight.detach()
    assert model._l2().item() - l2 == pytest.approx(0.05 * 3 * (w / 2).pow(2).sum().item(), rel=1e-4)
    # eval uses z_mean (deterministic); training samples z with std 0.01 noise
    assert torch.equal(model(b)["logits"], model(b)["logits"])
    model.train()
    out = model(b)
    out["model_loss"].backward()
    assert t["dec_out"].weight.grad is not None and model.image_proj["dec_out"].weight.grad is not None


def test_model_loss_is_added_to_combined_loss():
    from mmd_core.losses.combined_loss import CombinedLoss

    loss = CombinedLoss(pos_weight=1.0, contrastive_lambda=0.0, aux_lambda=0.0, ablation_mode="text_image")
    logits, labels = torch.zeros(4, 1), torch.tensor([0.0, 1.0, 0.0, 1.0])
    base = loss(logits=logits, labels=labels, output_dict={"logits": logits})["loss"]
    extra = loss(logits=logits, labels=labels, output_dict={"logits": logits, "model_loss": torch.tensor(2.5)})
    assert extra["loss"].item() == pytest.approx(base.item() + 2.5)
    assert extra["model_loss"].item() == pytest.approx(2.5)


def _classical_dir(tmp_path: Path) -> Path:
    df = make_table(600, seed=3)
    df["split"] = np.where(np.arange(600) % 5 == 0, "val", np.where(np.arange(600) % 5 == 1, "test", "train"))
    df.to_csv(tmp_path / "gossipcop.csv", index=False)
    report = {"passed": True, "failures": [], "image_modalities_allowed": False, "image_rate_by_label": {}}
    (tmp_path / "leakage_report.json").write_text(__import__("json").dumps(report))
    return tmp_path


@pytest.mark.parametrize("arch", ["TfidfLR", "TfidfSVM"])
def test_classical_baselines_learn_and_tune_on_val(tmp_path, arch):
    from projects.gossipcop.baselines.classical import run_classical

    processed = _classical_dir(tmp_path)
    config = {"ablation_mode": "text_only",
              "model": {"architecture": arch, "baseline": {"C_grid": [0.1, 1.0]}},
              "data": {"random_seed": 42},
              "training": {"early_stopping_metric": "auc_roc"},
              "paths": {"processed_dir": str(processed), "checkpoint_dir": str(tmp_path / "exp")}}
    result = run_classical(config, "cls")
    # 'rumor!' vs 'news' separates the synthetic classes perfectly
    assert result["test_metrics"]["auc_roc"] > 0.99
    assert result["test_metrics"]["threshold"] == result["val_metrics"]["best_threshold"]
    assert result["best_C"] in (0.1, 1.0)
    run = Path(result["run_dir"])
    assert run.parent == tmp_path / "runs" / "cls"  # runs_dir defaults to <checkpoint_dir>/../runs
    for name in ("metrics.json", "meta.json", "config.yaml", "predictions_val.csv", "predictions_test.csv",
                 "hyperparameter_search.csv"):
        assert (run / name).exists(), name
    pred = pd.read_csv(run / "predictions_test.csv")
    assert len(pred) == 120 and set(pred["label"]) == {0, 1}
    index = pd.read_csv(tmp_path / "runs" / "index.csv")
    assert index["status"].tolist() == ["success"] and index.loc[0, "seed"] == 42

    config["ablation_mode"] = "text_image"  # image modes stay blocked
    with pytest.raises(RuntimeError, match="image modalities are blocked"):
        run_classical(config, "cls")
    assert pd.read_csv(tmp_path / "runs" / "index.csv")["status"].tolist() == ["success", "failed"]


class _SyntheticMultimodal(torch.utils.data.Dataset):
    def __init__(self, n: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        self.y = (torch.rand(n, generator=g) < 0.3).float()
        self.y[:2] = torch.tensor([0.0, 1.0])  # both classes in every loader batch set
        self.ids = torch.randint(5, 100, (n, 12), generator=g)
        self.img = torch.randn(n, 3, 224, 224, generator=g)  # Swin needs its native input size
        self.meta = torch.randn(n, 3, generator=g)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {"label": self.y[i], "sample_id": str(i), "missing_image": False,
                "input_ids": self.ids[i], "attention_mask": torch.ones(12, dtype=torch.long),
                "pixel_values": self.img[i], "metadata": self.meta[i]}


@pytest.mark.parametrize("config_name", ["text_only_bert", "text_cnn", "mdvt", "cbfake", "spotfake", "eann", "mvae"])
def test_baselines_train_end_to_end_with_shared_trainer(tmp_path, config_name):
    from mmd_core.pipeline import load_project_config, run_experiment
    from projects.gossipcop.baselines import build_baseline

    tiny_bert = TINY_BERT
    config = load_project_config(f"configs/baselines/{config_name}.yaml", REPO_ROOT / "projects" / "gossipcop")
    config["model"]["text_model_name"] = tiny_bert
    config["model"]["baseline"].update(TEST_BASELINE_CFG)
    config["metadata_features"] = ["a", "b", "c"]
    config["paths"]["checkpoint_dir"] = str(tmp_path / "experiments")
    config["paths"]["runs_dir"] = str(tmp_path / "runs")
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
