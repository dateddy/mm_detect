"""PyTorch Dataset over the normalized GossipCop table (mmd_core sample contract)."""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from mmd_core.data.contract import USES_IMAGE, USES_METADATA, USES_TEXT

logger = logging.getLogger(__name__)


class GossipCopDataset(Dataset):
    """
    Args:
        df: rows of one split of ``data/processed/gossipcop.csv``.
        images_dir: directory that ``image_file`` paths are relative to.
        tokenizer: HuggingFace tokenizer (None when the mode has no text).
        image_transform: torchvision transform for this split.
        metadata: (len(df), n_features) float array, already scaled.
        ablation_mode: decides which modalities are loaded.
        max_text_len: tokenizer max length.
        image_size: side of the zero image returned when an image is missing.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        images_dir: str | Path,
        tokenizer,
        image_transform,
        metadata: Optional[np.ndarray],
        ablation_mode: str,
        max_text_len: int = 256,
        image_size: int = 224,
    ):
        self.df = df.reset_index(drop=True)
        self.images_dir = Path(images_dir)
        self.tokenizer = tokenizer
        self.image_transform = image_transform
        self.metadata = None if metadata is None else torch.as_tensor(metadata, dtype=torch.float32)
        self.max_text_len = max_text_len
        self.image_size = image_size

        self.load_text = ablation_mode in USES_TEXT
        self.load_image = ablation_mode in USES_IMAGE
        self.load_metadata = ablation_mode in USES_METADATA
        if self.load_text and tokenizer is None:
            raise ValueError(f"ablation_mode '{ablation_mode}' needs a tokenizer")
        if self.load_metadata and self.metadata is None:
            raise ValueError(f"ablation_mode '{ablation_mode}' needs metadata features")

        self.texts = [
            " ".join(p for p in (str(t).strip(), str(b).strip()) if p and p != "nan")
            for t, b in zip(self.df["title"].fillna(""), self.df["text"].fillna(""))
        ]
        self.labels = torch.tensor(self.df["label"].astype(float).to_numpy(), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, idx: int) -> Optional[torch.Tensor]:
        name = self.df.at[idx, "image_file"]
        if not isinstance(name, str) or not name:
            return None
        try:
            with Image.open(self.images_dir / name) as img:
                return self.image_transform(img.convert("RGB"))
        except (OSError, ValueError) as e:
            logger.warning(f"Could not load image {name}: {e}")
            return None

    def __getitem__(self, idx: int) -> dict:
        sample = {
            "label": self.labels[idx],
            "sample_id": str(self.df.at[idx, "id"]),
            "missing_image": False,
        }
        if self.load_text:
            enc = self.tokenizer(
                self.texts[idx],
                max_length=self.max_text_len,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            sample["input_ids"] = enc["input_ids"].squeeze(0)
            sample["attention_mask"] = enc["attention_mask"].squeeze(0)
        if self.load_image:
            pixels = self._load_image(idx)
            sample["missing_image"] = pixels is None
            sample["pixel_values"] = (
                pixels if pixels is not None else torch.zeros(3, self.image_size, self.image_size)
            )
        if self.load_metadata:
            sample["metadata"] = self.metadata[idx]
        return sample
