"""mmd_core dataset builder for the Vietnamese Facebook Ads project."""

from pathlib import Path

import numpy as np
import pandas as pd

from projects.fb_ads_vn.adapter.dataset import create_datasets

LABEL_COL = "misinformation"


def build_datasets(config: dict, tokenizer, image_transforms):
    """Return (train, val, test, train_labels) for ``mmd_core.pipeline.run_experiment``."""
    paths = config["paths"]
    splits_dir = Path(paths["processed_dir"]) / "splits"
    embeddings_dir = Path(paths["embeddings_dir"])

    train_ds, val_ds, test_ds = create_datasets(
        train_csv=str(splits_dir / "train.csv"),
        val_csv=str(splits_dir / "val.csv"),
        test_csv=str(splits_dir / "test.csv"),
        images_dir=paths["images_dir"],
        tokenizer=tokenizer,
        image_transforms=image_transforms,
        metadata_cols=config.get("metadata_features", []),
        offline_embeddings_dir=(
            str(embeddings_dir)
            if config.get("data", {}).get("use_offline_embeddings", False) and embeddings_dir.exists()
            else None
        ),
        ablation_mode=config.get("ablation_mode", "full"),
        text_cols=config.get("text", {}).get("columns"),
        max_text_len=config.get("model", {}).get("max_text_len", 256),
    )

    train_labels = pd.read_csv(splits_dir / "train.csv")[LABEL_COL].astype(int).to_numpy()
    return train_ds, val_ds, test_ds, np.asarray(train_labels)
