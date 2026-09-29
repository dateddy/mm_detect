"""mmd_core dataset builder for the GossipCop project."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from projects.gossipcop.adapter.dataset import GossipCopDataset
from projects.gossipcop.adapter.leakage import assert_mode_allowed, load_report


def build_datasets(config: dict, tokenizer, image_transforms):
    """Return (train, val, test, train_labels) for ``mmd_core.pipeline.run_experiment``."""
    paths = config["paths"]
    processed = Path(paths["processed_dir"])
    mode = config.get("ablation_mode", "full")

    # Refuse to train when prepare_data/check_leakage flagged the data.
    assert_mode_allowed(load_report(processed / "leakage_report.json"), mode)

    df = pd.read_csv(processed / "gossipcop.csv", dtype={"id": str}, keep_default_na=False,
                     na_values={"tweet_count": [""]})
    features = config.get("metadata_features", [])
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"metadata_features not in gossipcop.csv: {missing}; re-run prepare_data.py")

    with open(processed / "metadata_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    if list(scaler.feature_names_in_) != list(features):
        raise ValueError(
            f"metadata_scaler was fit on {list(scaler.feature_names_in_)}, "
            f"config lists {features}; re-run prepare_data.py"
        )

    datasets = []
    for split in ("train", "val", "test"):
        part = df[df["split"] == split].reset_index(drop=True)
        meta = scaler.transform(part[features].astype(float)) if features else None
        datasets.append(
            GossipCopDataset(
                part,
                images_dir=paths["images_dir"],
                tokenizer=tokenizer,
                image_transform=image_transforms[split],
                metadata=meta,
                ablation_mode=mode,
                max_text_len=config["model"].get("max_text_len", 256),
                image_size=config["model"].get("image_size", 224),
            )
        )

    train_labels = datasets[0].df["label"].astype(int).to_numpy()
    return datasets[0], datasets[1], datasets[2], np.asarray(train_labels)
