"""Leakage checks for the normalized GossipCop table.

Hard failures (the dataset must not be trained on):
    - an id or a duplicate group in more than one split
    - a normalized title in more than one split
    - a metadata feature that is constant on the train split

Image gate (image modalities are blocked, text/metadata stay allowed):
    - image availability differs between classes by more than
      IMAGE_RATE_GAP_MAX (the old crawl: 0% fake vs 50% real)

Warnings (reported, not blocking):
    - identical image files (same MD5) in more than one split
    - a single metadata feature with train AUC above SINGLE_FEATURE_AUC_WARN
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from projects.gossipcop.adapter.splits import normalize_title

IMAGE_RATE_GAP_MAX = 0.10
SINGLE_FEATURE_AUC_WARN = 0.90

IMAGE_MODES = {
    "full", "full_no_contrastive", "full_no_modality_dropout", "full_no_dropout",
    "full_no_metadata_in_fusion", "full_no_attention", "full_no_gating",
    "image_only", "text_image", "image_metadata",
}


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_checks(df: pd.DataFrame, features: list[str], images_dir: str | Path) -> dict:
    images_dir = Path(images_dir)
    failures, warnings = [], []

    # ---- split integrity ----------------------------------------------------
    id_splits = df.groupby("id")["split"].nunique()
    if (id_splits > 1).any():
        failures.append(f"{int((id_splits > 1).sum())} ids appear in more than one split")
    group_splits = df.groupby("group_id")["split"].nunique()
    if (group_splits > 1).any():
        failures.append(f"{int((group_splits > 1).sum())} duplicate groups span splits")
    titles = df["title"].fillna("").map(normalize_title)
    title_splits = df.assign(_t=titles).loc[titles != ""].groupby("_t")["split"].nunique()
    n_title_cross = int((title_splits > 1).sum())
    if n_title_cross:
        failures.append(f"{n_title_cross} normalized titles appear in more than one split")

    # ---- image availability by class ---------------------------------------
    has_image = df["image_file"].fillna("") != ""
    rate = {int(k): float(v) for k, v in has_image.groupby(df["label"]).mean().items()}
    gap = abs(rate.get(1, 0.0) - rate.get(0, 0.0))
    image_allowed = gap <= IMAGE_RATE_GAP_MAX and has_image.any()
    if not image_allowed:
        warnings.append(
            f"image modalities BLOCKED: image availability fake={rate.get(1, 0.0):.3f} "
            f"vs real={rate.get(0, 0.0):.3f} (gap {gap:.3f} > {IMAGE_RATE_GAP_MAX})"
        )

    # ---- identical images across splits ------------------------------------
    n_img_cross = 0
    if has_image.any():
        hashes = df.loc[has_image, "image_file"].map(lambda f: _file_md5(images_dir / f))
        img_splits = df.loc[has_image].assign(_h=hashes).groupby("_h")["split"].nunique()
        n_img_cross = int((img_splits > 1).sum())
        if n_img_cross:
            warnings.append(f"{n_img_cross} identical image files appear in more than one split")

    # ---- metadata features on train ----------------------------------------
    train = df[df["split"] == "train"]
    feature_auc = {}
    for col in features:
        values = train[col].astype(float)
        if values.nunique() <= 1:
            failures.append(f"metadata feature '{col}' is constant on train")
            continue
        auc = float(roc_auc_score(train["label"], values))
        feature_auc[col] = max(auc, 1.0 - auc)
        if feature_auc[col] > SINGLE_FEATURE_AUC_WARN:
            warnings.append(f"feature '{col}' alone reaches train AUC {feature_auc[col]:.3f}")
    has_image_auc = (
        float(max(roc_auc_score(train["label"], has_image[train.index]),
                  1 - roc_auc_score(train["label"], has_image[train.index])))
        if has_image[train.index].nunique() > 1 else 0.5
    )

    split_stats = {
        s: {"rows": int((df["split"] == s).sum()), "fake_rate": float(df.loc[df["split"] == s, "label"].mean())}
        for s in ("train", "val", "test")
    }
    return {
        "passed": not failures,
        "image_modalities_allowed": bool(image_allowed),
        "failures": failures,
        "warnings": warnings,
        "splits": split_stats,
        "image_rate_by_label": rate,
        "has_image_train_auc": has_image_auc,
        "identical_images_across_splits": n_img_cross,
        "titles_across_splits": n_title_cross,
        "feature_train_auc": feature_auc,
    }


def load_report(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def assert_mode_allowed(report: dict, ablation_mode: str) -> None:
    """Raise if the dataset failed its checks or the mode needs a blocked modality."""
    if not report["passed"]:
        raise RuntimeError("GossipCop leakage check failed: " + "; ".join(report["failures"]))
    if ablation_mode in IMAGE_MODES and not report["image_modalities_allowed"]:
        raise RuntimeError(
            f"ablation_mode '{ablation_mode}' uses images, but image modalities are blocked "
            f"for this dataset: image rate by label = {report['image_rate_by_label']}. "
            "Use a text/metadata mode (text_only, metadata_only, text_metadata) or a source "
            "with images for both classes."
        )
