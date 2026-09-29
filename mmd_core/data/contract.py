"""Sample contract between project dataset adapters and mmd_core models.

Every project adapter's ``Dataset.__getitem__`` must return a dict with:

Always:
    label          float32 scalar tensor, 1.0 = positive class (fake / misleading)
    sample_id      str
    missing_image  bool, True when the sample has no real image

Text modality (online mode):
    input_ids       LongTensor (max_text_len,)
    attention_mask  LongTensor (max_text_len,)
Text modality (offline embeddings mode):
    text_emb        FloatTensor (encoder_dim,)

Image modality (online mode):
    pixel_values    FloatTensor (3, H, W); all zeros when missing_image is True
Image modality (offline embeddings mode):
    image_emb       FloatTensor (encoder_dim,)

Metadata modality:
    metadata        FloatTensor (len(config["metadata_features"]),), already scaled

Only the modalities used by the ablation mode are required; ``collate_fn`` in
``mmd_core/data/collate.py`` stacks whatever keys are present.
"""

from typing import Any, Dict

import torch

USES_TEXT = {
    "full", "full_no_contrastive", "full_no_modality_dropout", "full_no_dropout",
    "full_no_metadata_in_fusion", "full_no_attention", "full_no_gating",
    "text_only", "text_image", "text_metadata",
}
USES_IMAGE = {
    "full", "full_no_contrastive", "full_no_modality_dropout", "full_no_dropout",
    "full_no_metadata_in_fusion", "full_no_attention", "full_no_gating",
    "image_only", "text_image", "image_metadata",
}
USES_METADATA = {
    "full", "full_no_contrastive", "full_no_modality_dropout", "full_no_dropout",
    "full_no_metadata_in_fusion", "full_no_attention", "full_no_gating",
    "metadata_only", "text_metadata", "image_metadata",
}


def validate_sample(sample: Dict[str, Any], ablation_mode: str) -> None:
    """Raise a descriptive error if ``sample`` violates the contract for ``ablation_mode``."""
    problems = []

    for key in ("label", "sample_id", "missing_image"):
        if key not in sample:
            problems.append(f"missing required key '{key}'")
    label = sample.get("label")
    if isinstance(label, torch.Tensor) and (label.dim() != 0 or label.dtype != torch.float32):
        problems.append(f"'label' must be a float32 scalar tensor, got {label.dtype} {tuple(label.shape)}")

    if ablation_mode in USES_TEXT and not (
        {"input_ids", "attention_mask"} <= sample.keys() or "text_emb" in sample
    ):
        problems.append("text modality requires 'input_ids'+'attention_mask' or 'text_emb'")
    if ablation_mode in USES_IMAGE and not ("pixel_values" in sample or "image_emb" in sample):
        problems.append("image modality requires 'pixel_values' or 'image_emb'")
    if ablation_mode in USES_METADATA:
        meta = sample.get("metadata")
        if meta is None:
            problems.append("metadata modality requires 'metadata'")
        elif meta.dim() != 1:
            problems.append(f"'metadata' must be 1-D, got shape {tuple(meta.shape)}")

    if problems:
        raise ValueError(
            f"Dataset sample violates mmd_core contract (ablation_mode='{ablation_mode}'): "
            + "; ".join(problems)
        )
