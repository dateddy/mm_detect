"""Tests of the version 2 data, splits, metrics, crops and neural models."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from projects.fb_ads_vn.adapter import text_v2
from projects.fb_ads_vn.adapter.creative_crop import locate_creative
from projects.fb_ads_vn.adapter.evaluation_v2 import paired_bootstrap, text_weights
from projects.fb_ads_vn.adapter.score_store import ScoreStore
from projects.fb_ads_vn.adapter.splits_v2 import purge_by_hash
from projects.fb_ads_vn.adapter.table_v2 import METADATA_FEATURES, build_splits, build_table, save_splits, split_rows

WORDS = "giảm giá sốc hôm nay mua ngay kem trị nám thuốc đông y áo thun nhà đất phim truyện máy lọc".split()


@pytest.fixture(scope="module")
def raw():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(400):
        page = int(rng.integers(0, 80))
        text = " ".join(rng.choice(WORDS, 14)) + f" mã{i % 150}"
        start = pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(rng.integers(0, 300)))
        rows.append({
            "id": str(i), "page_id": str(page), "page_name": f"Trang {page}",
            "ad_creation_time": start, "ad_delivery_start_time": start,
            "ad_delivery_stop_time": start + pd.Timedelta(days=5) if i % 3 else None,
            "ad_creative_bodies": str([text]), "ad_creative_link_titles": "['Mua ngay']",
            "publisher_platforms": "['facebook', 'instagram']", "target_ages": "['18', '65+']",
            "target_gender": "All", "target_locations": "[{'name': 'Hà Nội', 'excluded': False}]",
            "languages": "['vi']", "misinformation": float((page + i % 2) % 2),
        })
    rows[7]["ad_creative_bodies"] = "['This ad was run by an account or Page we later disabled for not following our rules.']"
    return pd.DataFrame(rows).astype({"ad_creation_time": str, "ad_delivery_start_time": str})


@pytest.fixture(scope="module")
def table(raw):
    built, report = build_table(raw)
    assert report["platform_notice"] == 1 and "7" not in set(built["id"])
    return pd.concat([built, build_splits(built).drop(columns="id")], axis=1)


# --- text --------------------------------------------------------------------

@pytest.mark.parametrize("raw_text, expected", [
    ("Giá 1.000 đồng, chỉ 5 trong hôm nay", "Giá 1.000 đồng, chỉ 5 trong hôm nay"),
    ("#GiảmCân NGAY!!! https://x.vn/a?b=1", "GiảmCân NGAY!!!"),
    ("đẹpppppp <br> @shop.abc xem", "đẹpp xem"),
])
def test_clean_text_keeps_meaning(raw_text, expected):
    assert text_v2.clean_text_v2(raw_text) == expected


def test_caps_ratio_uses_raw_text():
    features = text_v2.row_text_features(pd.Series(["MUA NGAY hôm nay", "mua ngay hôm nay"]))
    assert features["caps_word_ratio"].tolist() == [0.5, 0.0]


def test_history_only_looks_back():
    day = pd.Timestamp("2025-01-01")
    df = pd.DataFrame({"page_id": ["a", "a", "a", "b"], "text_key": ["x", "x", "y", "x"],
                       "start": [day, day + pd.Timedelta(days=3), day + pd.Timedelta(days=30), day],
                       "stop": [day + pd.Timedelta(days=2), pd.NaT, pd.NaT, pd.NaT]})
    h = text_v2.page_history_features(df)
    assert h["page_prior_ads"].tolist() == [0, 1, 2, 0]
    assert h["page_prior_ads_7d"].tolist() == [0, 1, 0, 0]
    assert h["page_prior_mean_duration"].tolist() == [0, 2, 2, 0]


# --- splits and metrics --------------------------------------------------------

def test_splits_share_no_page_and_no_text(table):
    tested = []
    for name in [c for c in table if c.startswith("fold")] + ["temporal"]:
        parts = [set(r) for r in split_rows(table, name)]
        for column in ("page_id", "text_key"):
            values = [set(table[column].iloc[list(p)]) - {""} for p in parts]
            assert not (values[0] & values[1] or values[0] & values[2] or values[1] & values[2]), (name, column)
        if name.startswith("fold"):
            tested += list(parts[2])
    assert sorted(tested) == list(range(len(table)))
    train, _, test = split_rows(table, "temporal")
    assert table["start"].iloc[train].max() < table["start"].iloc[test].min()


def test_changed_splits_set_old_scores_aside(tmp_path):
    splits = pd.DataFrame({"id": ["1", "2"], "fold0": ["train", "test"]})
    save_splits(splits, tmp_path)
    (tmp_path / "predictions").mkdir()
    save_splits(splits, tmp_path)
    assert (tmp_path / "predictions").exists()
    save_splits(splits.assign(fold0=["purged", "test"]), tmp_path)
    assert not (tmp_path / "predictions").exists() and (tmp_path / "predictions_old_1").exists()


def test_purge_by_hash_removes_near_copies():
    flip = lambda h, bits: (int(h, 16) ^ ((1 << bits) - 1)).to_bytes(32, "big").hex()
    base = np.random.default_rng(0).bytes(32).hex()
    other = np.random.default_rng(1).bytes(32).hex()
    split = pd.Series(["train", "train", "train", "train", "val", "test"])
    hashes = pd.Series([flip(base, 5), flip(base, 40), "", other, other, base])
    assert purge_by_hash(split, hashes).tolist() == ["purged", "train", "train", "purged", "val", "test"]


def test_text_weights_count_each_text_once():
    assert text_weights(["a", "a", "b", "", ""]).tolist() == [0.5, 0.5, 1, 1, 1]


def test_paired_bootstrap_sees_a_clear_gain_and_no_gain():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    good, bad = y + rng.normal(0, 0.4, 600), y + rng.normal(0, 3, 600)
    df = pd.DataFrame({"label": y, "page_id": rng.integers(0, 60, 600).astype(str), "fold": np.arange(600) % 2,
                       "weight": 1.0, "good": good, "bad": bad, "good__hit": good > 0.5, "bad__hit": bad > 0.5})
    assert paired_bootstrap(df, "good", "bad", n=200)["auc"]["low"] > 0.1
    assert paired_bootstrap(df, "good", "good", n=20)["f1"] == {"diff": 0, "low": 0, "high": 0}


def test_score_store_round_trip_and_mismatch(tmp_path):
    store, ids = ScoreStore(tmp_path), np.array(["11", "22", "33", "44"])
    val, test = np.array([0]), np.array([2, 3])
    store.save("m", 1, "fold0", ids, val, test, [0.1], [0.2, 0.3])
    p_val, p_test = store.load("m", 1, "fold0", ids, val, test)
    assert p_val.tolist() == [0.1] and p_test.tolist() == [0.2, 0.3]
    assert store.methods() == ["m"] and store.seeds("m") == [1]
    with pytest.raises(ValueError):
        store.load("m", 1, "fold0", ids, val, np.array([1, 3]))


# --- screenshots -----------------------------------------------------------------

def screenshot(kind):
    if kind == "error":
        return Image.new("RGB", (1920, 912), (32, 33, 36))
    image = Image.new("RGB", (1920, 912), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((1900, 0, 1919, 911), fill=(40, 40, 40))
    if kind == "blank":
        return image
    bottom = {"ad": 570, "white_product": 570, "notice": 264}[kind]
    draw.rectangle((782, 43, 1118, bottom), outline=(180, 180, 180), width=2)
    draw.text((820, 60), "Page name")
    if kind == "ad":
        noise = np.random.default_rng(0).integers(0, 200, (330, 333, 3), dtype=np.uint8)
        image.paste(Image.fromarray(noise), (784, 191))
    if kind == "white_product":
        draw.ellipse((900, 250, 1000, 480), fill=(120, 180, 90))
    return image


@pytest.mark.parametrize("kind, status", [
    ("ad", "ok"), ("white_product", "fallback"), ("notice", "notice"), ("error", "error"), ("blank", "blank")])
def test_locate_creative(kind, status):
    found = locate_creative(screenshot(kind))
    assert found.status == status
    assert (found.box is not None) == (status in ("ok", "fallback"))
    if kind == "ad":
        assert np.abs(np.subtract(found.box, (784, 191, 1117, 521))).max() <= 2


# --- neural models ---------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny_models(tmp_path_factory):
    """Random two-layer encoders on disk, loaded exactly as the real ones are."""
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (PreTrainedTokenizerFast, SiglipConfig, SiglipImageProcessor, SiglipModel,
                              XLMRobertaConfig, XLMRobertaModel)

    root = tmp_path_factory.mktemp("models")
    vocab = {t: i for i, t in enumerate(["<s>", "<pad>", "</s>", "<unk>", *WORDS])}
    core = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=core, pad_token="<pad>", unk_token="<unk>",
                            bos_token="<s>", eos_token="</s>").save_pretrained(root / "text")
    size = dict(hidden_size=16, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2)
    XLMRobertaModel(XLMRobertaConfig(vocab_size=len(vocab), max_position_embeddings=80, **size)).save_pretrained(root / "text")
    SiglipModel(SiglipConfig(text_config={**size, "vocab_size": 20},
                             vision_config={**size, "image_size": 32, "patch_size": 16})).save_pretrained(root / "image")
    SiglipImageProcessor(size={"height": 32, "width": 32}).save_pretrained(root / "image")
    return root


def neural_config(root, **changes):
    from projects.fb_ads_vn.adapter.neural_v2 import resolve_config

    return resolve_config({"inputs": ["text", "image", "meta"], "text_model": str(root / "text"),
                           "image_model": str(root / "image"), "image_size": 32, "max_length": 32, "hidden": 16,
                           "epochs": 2, "batch_size": 16, "num_workers": 0, **changes})


@pytest.mark.parametrize("changes", [
    {"fusion": "concat"}, {"fusion": "max"}, {"fusion": "gmu"}, {"fusion": "experts"},
    {"fusion": "concat", "adversary": "page"}, {"inputs": ["text"]}, {"inputs": ["meta"]},
    {"fusion": "experts", "inputs": ["text", "meta"]}, {"fusion": "experts", "freeze_encoders": True}])
def test_every_method_trains(table, tiny_models, tmp_path, changes):
    import torch
    from projects.fb_ads_vn.adapter.neural_v2 import train_and_score

    df = table.copy()
    df["image_usable"] = np.arange(len(df)) % 3 > 0
    for i in df.loc[df["image_usable"], "id"]:
        Image.new("RGB", (40, 60), (int(i) % 255, 90, 30)).save(tmp_path / f"{i}.jpg")
    rows = split_rows(df, "fold0")
    p_val, p_test, info = train_and_score(df, rows, neural_config(tiny_models, **changes), 0,
                                          torch.device("cpu"), tmp_path, log=lambda _: None)
    assert len(p_val) == len(rows[1]) and len(p_test) == len(rows[2])
    assert np.isfinite(p_test).all() and p_test.std() > 0
    assert 1 <= info["best_epoch"] <= 2


def test_expert_fusion_ignores_missing_modalities(tiny_models):
    import torch
    from projects.fb_ads_vn.adapter.neural_v2 import AdModel, load_encoders

    torch.manual_seed(0)
    config = neural_config(tiny_models, fusion="experts")
    _, text, _, image = load_encoders(config)
    model = AdModel(config, len(METADATA_FEATURES), 0.6, 0, text, image).eval()
    batch = {"input_ids": torch.randint(4, 12, (3, 8)), "attention_mask": torch.ones(3, 8, dtype=torch.long),
             "pixels": torch.randn(3, 3, 32, 32), "meta": torch.randn(3, len(METADATA_FEATURES)),
             "has": torch.tensor([[1, 1, 1], [1, 0, 1], [0, 0, 0]], dtype=torch.bool)}
    out = model(batch)
    assert torch.allclose(out["weights"].sum(1), torch.tensor([1.0, 1.0, 0.0]))
    assert out["weights"][1, 1] == 0 and out["logit"][2] == 0
    changed = model({**batch, "pixels": batch["pixels"] + 5})
    assert torch.allclose(changed["logit"][1], out["logit"][1])
    assert not torch.allclose(changed["logit"][0], out["logit"][0])


def test_experts_can_learn(tiny_models, table, tmp_path):
    """The label is written into one metadata column; the model must find it."""
    import torch
    from projects.fb_ads_vn.adapter.neural_v2 import train_and_score

    df = table.copy()
    df["emoji_count"] = df["label"] * 5.0
    config = neural_config(tiny_models, inputs=["text", "meta"], fusion="experts", epochs=12, patience=12,
                           head_lr=5e-3, max_copies=100)
    _, _, info = train_and_score(df, split_rows(df, "fold0"), config, 0, torch.device("cpu"), tmp_path,
                                 log=lambda _: None)
    assert info["val_metric"] > 0.95


# --- scripts, end to end on made-up data -------------------------------------------

@pytest.fixture(scope="module")
def tiny_vlm(tmp_path_factory):
    """A random Qwen3-VL of a few thousand weights with a word-level tokenizer."""
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    special = ["<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
               "<|video_pad|>", "<unk>"]
    vocab = {t: i for i, t in enumerate([*special, "Yes", "No", *WORDS])}
    core = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    template = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{% for c in m.content %}"
                "{% if c.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ c.text }}{% endif %}"
                "{% endfor %}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, pad_token="<|im_end|>", unk_token="<unk>", additional_special_tokens=special[:6])
    root = tmp_path_factory.mktemp("vlm")
    transformers.Qwen3VLProcessor(
        image_processor=transformers.Qwen2VLImageProcessor(patch_size=16, merge_size=2, min_pixels=1024, max_pixels=4096),
        tokenizer=tokenizer, video_processor=transformers.Qwen3VLVideoProcessor(), chat_template=template,
    ).save_pretrained(root)
    ids = {n: vocab[t] for n, t in (("image_token_id", "<|image_pad|>"), ("video_token_id", "<|video_pad|>"),
                                    ("vision_start_token_id", "<|vision_start|>"), ("vision_end_token_id", "<|vision_end|>"))}
    config = transformers.Qwen3VLConfig(
        text_config=dict(vocab_size=len(vocab), hidden_size=32, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2, head_dim=16,
                         rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [4, 2, 2]}),
        vision_config=dict(depth=2, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=32,
                           patch_size=16, num_position_embeddings=16, deepstack_visual_indexes=[0]), **ids)
    transformers.Qwen3VLForConditionalGeneration(config).save_pretrained(root)
    return root


def test_page_name_is_shown_only_when_asked(tiny_vlm, tmp_path):
    from transformers import AutoProcessor
    from projects.fb_ads_vn.scripts.run_vlm_v2 import Prompter

    df = pd.DataFrame({"id": ["1"], "text": ["mua {page} ngay"], "page_name": ["TrangX"], "image_usable": [False]})
    template = (REPO_ROOT / "projects/fb_ads_vn/configs/v2/vlm_prompt.txt").read_text()
    for show in (True, False):
        processor, seen = AutoProcessor.from_pretrained(tiny_vlm), []
        prompter = Prompter(df, processor, template, tmp_path, 100, 32, show)
        original = processor.apply_chat_template
        processor.apply_chat_template = lambda m, **k: seen.append(m[0]["content"][0]["text"]) or original(m, **k)
        prompter([0])
        assert ("TrangX" in seen[0]) == show
        assert "mua {page} ngay" in seen[0] and seen[0].count("{") == 1


def run_script(name, *options):
    import subprocess

    done = subprocess.run([sys.executable, str(REPO_ROOT / "projects/fb_ads_vn/scripts" / name), *map(str, options)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-1500:] + done.stderr[-3000:]
    return done.stdout


def test_scripts_from_raw_data_to_table(raw, tiny_models, tiny_vlm, tmp_path):
    import yaml

    data, folds = tmp_path / "v2", ["fold0", "fold1", "fold2", "fold3", "fold4"]
    raw.to_csv(tmp_path / "raw.csv", index=False)
    run_script("prepare_data_v2.py", "--raw", tmp_path / "raw.csv", "--out", data)
    (tmp_path / "shots").mkdir()
    for i in raw["id"]:
        kind = ("ad", "white_product", "error")[int(i) % 3]
        shot = screenshot(kind)
        if kind == "ad":  # a picture of its own, or all would be copies of one
            noise = np.random.default_rng(int(i)).integers(0, 200, (11, 11, 3), dtype=np.uint8)
            shot.paste(Image.fromarray(noise).resize((333, 330)), (784, 191))
        shot.save(tmp_path / "shots" / f"{i}.png")
    out = run_script("prepare_images_v2.py", "--images", tmp_path / "shots", "--data", data, "--workers", 2)
    assert '"error": 133' in out

    config = {k: v for k, v in neural_config(tiny_models, fusion="experts", epochs=1).items()}
    (tmp_path / "methods.yaml").write_text(yaml.safe_dump({"experts": config}))
    neural = ("train_neural_v2.py", "--config", tmp_path / "methods.yaml", "--data", data,
              "--methods", "experts", "--device", "cpu", "--seeds", 0, 1)
    run_script(*neural)
    assert "all done" in run_script(*neural)

    vlm = ("--model", tiny_vlm, "--data", data, "--device", "cpu", "--epochs", 1)
    run_script("run_vlm_v2.py", "--mode", "zero_shot", *vlm)
    run_script("run_vlm_v2.py", "--mode", "zero_shot", "--show-page", *vlm)
    run_script("run_vlm_v2.py", "--mode", "lora", "--splits", *folds, *vlm)
    out = run_script("summarize_v2.py", "--data", data, "--results", tmp_path / "results", "--bootstrap", 20,
                     "--combine", "all=experts+vlm_lora", "--reference", "vlm_zero_shot")
    summary = pd.read_csv(tmp_path / "results/folds_summary.csv", index_col="method")
    assert set(summary.index) == {"experts", "vlm_lora", "vlm_zero_shot", "vlm_zero_shot_page", "all"}
    assert summary.loc["experts", "seeds"] == 2 and summary.loc["all", "f1_low"] <= summary.loc["all", "f1_high"]


def test_topic_auc_ignores_what_the_topic_alone_tells():
    from sklearn.metrics import roc_auc_score
    from projects.fb_ads_vn.adapter.evaluation_v2 import topic_auc

    rng = np.random.default_rng(0)
    n = 600
    topic = rng.integers(0, 2, n)
    label = (rng.random(n) < np.where(topic, 0.9, 0.2)).astype(int)
    frame = pd.DataFrame({
        "label": label, "page_id": rng.integers(0, 60, n), "fold": "fold0", "weight": 1.0,
        "topic": np.where(topic, "a", "b"), "p": np.round(label + rng.normal(size=n), 1), "only_topic": topic})
    table = topic_auc(frame, "only_topic", n=20)
    a = frame[frame["topic"] == "a"]
    assert table.loc["a", "auc"] == pytest.approx(roc_auc_score(a["label"], a["p"]))
    assert roc_auc_score(label, topic) > 0.8
    assert topic_auc(frame, method="only_topic", n=5).loc["within_topics", "auc"] == 0.5
    assert table.loc["within_topics", "auc_diff_low"] > 0


def test_topics_read_styled_and_broken_letters():
    from projects.fb_ads_vn.adapter.topics_v2 import topic_of

    assert topic_of("𝐓𝐫𝐢̣ 𝐧𝐚́𝐦 tận gốc") == "beauty_health"
    assert topic_of("Hủy M,ỡ + Siết eo") == "beauty_health"
    assert topic_of("Xem tiếp", "Ns-zhongj113") == "film_novel"
    assert topic_of("XẢ_KHO 79k/ 3 lọ") == "shopping"
    assert topic_of("Hello") == "other"


def test_ladder_protocols_remove_the_overlap_they_name():
    from projects.fb_ads_vn.adapter.splits_v2 import NearDuplicateIndex
    from projects.fb_ads_vn.scripts.split_ladder import overlap, protocol_splits

    rng = np.random.default_rng(0)
    n = 800
    text = rng.integers(0, 150, n)
    words = [" ".join(rng.choice(list("abcdefghijklmnop"), 12)) for _ in range(150)]
    df = pd.DataFrame({"label": rng.integers(0, 2, n), "page_id": rng.integers(0, 90, n).astype(str),
                       "text_key": [words[t] for t in text],
                       "start": pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 90, n), "D")})
    splits = protocol_splits(df, 0, NearDuplicateIndex(df["text_key"]))
    for protocol, parts in splits.items():
        for name, (train, val, test) in parts.items():
            assert not set(train) & set(test) and not set(val) & set(test) and not set(train) & set(val)
            seen = overlap(df, train, test)
            if protocol in ("page", "page_exact", "page_near", "page_small", "time_near"):
                assert seen["test_page_seen"] == 0
            if protocol in ("page_exact", "page_near", "time_near"):
                assert seen["test_text_seen"] == 0
    for small, near in (("page_small", "page_near"), ("time_small", "time_near")):
        for name in splits[small]:
            y = df["label"].to_numpy()
            assert np.bincount(y[splits[small][name][0]]).tolist() == np.bincount(y[splits[near][name][0]]).tolist()
            assert (splits[small][name][2] == splits[near][name][2]).all()


def test_ids_damaged_by_a_spreadsheet_are_repaired(raw):
    damaged = raw.head(20).copy()
    damaged["ad_snapshot_url"] = [f"https://x/render_ad/?id={9000 + i}&k=1" for i in range(20)]
    damaged["id"] = ["1,36168E+15"] * 2 + [str(9000 + i) for i in range(2, 20)]
    built, report = build_table(damaged)
    assert report["repaired_id"] == 2 and {"9000", "9001"} <= set(built["id"])


def _card(height, draw):
    page = Image.new("RGB", (1920, 912), "white")
    pen = ImageDraw.Draw(page)
    pen.rectangle((782, 43, 1118, 43 + height), outline=(200, 200, 200))
    draw(pen)
    return page


def test_crop_keeps_the_white_parts_of_a_picture():
    def draw(pen):  # white on the right at the top, white everywhere at the bottom
        pen.rectangle((783, 200, 1000, 300), fill="navy")
        pen.rectangle((783, 300, 1117, 330), fill="navy")
        pen.rectangle((900, 400, 1000, 500), fill="red")
    status, box = locate_creative(_card(520, draw))
    assert status == "ok" and box[1] == 200 and box[3] > 500


def test_missing_video_is_not_a_picture():
    status, box = locate_creative(_card(170, lambda pen: pen.rectangle((783, 120, 1117, 178), fill=(128, 128, 128))))
    assert (status, box) == ("no_video", None)
