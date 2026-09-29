"""Model-equivalence snapshot used to guard the mmd_core refactor.

Builds every ablation mode with a fixed seed, runs a fixed synthetic batch
through it (eval and train mode) and through CombinedLoss, and records
per-tensor checksums plus outputs. The package prefix is a parameter so the
same harness can snapshot the pre-refactor ``src`` tree and the post-refactor
``mmd_core`` tree.

Usage:
    python tests/regression/snapshot.py --pkg src --out tests/regression/reference.pt
"""

import argparse
import copy
import importlib
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

MODES = [
    "full", "full_no_contrastive", "full_no_modality_dropout", "full_no_dropout",
    "full_no_metadata_in_fusion", "full_no_attention", "full_no_gating",
    "text_only", "image_only", "metadata_only",
    "text_image", "text_metadata", "image_metadata",
]

# Frozen copy of the FB-Ads base config values that affect model construction.
# Kept inline so the snapshot does not depend on where configs/ lives.
BASE_CONFIG = yaml.safe_load(
    """
model:
  text_model_name: "vinai/phobert-base-v2"
  image_model_name: "vit_base_patch16_224"
  max_text_len: 256
  image_size: 224
  projection_dim: 256
  num_attn_heads: 8
  num_attn_layers: 1
  projection_dropout: 0.1
  attention_dropout: 0.1
  use_selective_attention: true
  attn_gate_init_logit: -2.0
  sample_gate_hidden: 64
  sample_gate_init_bias: -1.0
  classifier_dropout: 0.3
  aux_dropout: 0.2
  metadata_input_dim: 16
data:
  estimated_pos_rate: 0.609
training:
  modality_dropout: 0.15
  text_modality_dropout_p: 0.0
  image_modality_dropout_p: 0.15
loss:
  contrastive_lambda: 0.1
  contrastive_temperature_init: 0.07
  aux_lambda: 0.1
metadata_features: [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
"""
)


def make_batch(seed: int = 123) -> dict:
    g = torch.Generator().manual_seed(seed)
    b, seq = 4, 32
    attention_mask = torch.ones(b, seq, dtype=torch.long)
    attention_mask[1, 20:] = 0
    attention_mask[3, 10:] = 0
    return {
        "input_ids": torch.randint(5, 1000, (b, seq), generator=g),
        "attention_mask": attention_mask,
        "pixel_values": torch.randn(b, 3, 224, 224, generator=g),
        "metadata": torch.randn(b, 16, generator=g),
        "missing_image": [False, True, False, False],
        "label": torch.tensor([0.0, 1.0, 1.0, 0.0]),
    }


def checksums(model: torch.nn.Module) -> dict:
    out = {}
    for name, t in model.state_dict().items():
        t64 = t.detach().double()
        out[name] = (tuple(t.shape), float(t64.sum()), float((t64 * t64).sum()))
    return out


def _detach(x):
    if isinstance(x, torch.Tensor):
        return x.detach().clone()
    return x


def run_mode(pkg: str, mode: str) -> dict:
    models = importlib.import_module(f"{pkg}.models")
    losses = importlib.import_module(f"{pkg}.losses.combined_loss")
    seed_mod = importlib.import_module(f"{pkg}.utils.seed")

    config = copy.deepcopy(BASE_CONFIG)
    config["ablation_mode"] = mode

    seed_mod.set_seed(0)
    model = models.build_model(config)
    loss_fn = losses.CombinedLoss(
        pos_weight=1.5,
        contrastive_lambda=config["loss"]["contrastive_lambda"],
        contrastive_temperature_init=config["loss"]["contrastive_temperature_init"],
        ablation_mode=mode,
        aux_lambda=config["loss"]["aux_lambda"],
    )

    record = {
        "class": type(model).__name__,
        "n_params": sum(p.numel() for p in model.parameters()),
        "n_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "checksums": checksums(model),
    }

    batch = make_batch()
    for phase in ("eval", "train"):
        model.train(phase == "train")
        torch.manual_seed(7)
        # Gradients stay enabled: InfoNCELoss asserts its inputs require grad.
        out = model(batch)
        loss = loss_fn(
            out["logits"], batch["label"], output_dict=out, is_multimodal=out.get("is_multimodal", True)
        )
        record[f"{phase}_outputs"] = {k: _detach(v) for k, v in out.items()}
        record[f"{phase}_loss"] = {k: _detach(v) for k, v in loss.items()}
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkg", default="src")
    parser.add_argument("--out", required=True)
    parser.add_argument("--modes", nargs="+", default=MODES)
    args = parser.parse_args()

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    snapshot = {}
    for mode in args.modes:
        print(f"[snapshot] {args.pkg} :: {mode}", flush=True)
        snapshot[mode] = run_mode(args.pkg, mode)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(snapshot, args.out)
    print(f"[snapshot] saved {len(snapshot)} modes -> {args.out}")


if __name__ == "__main__":
    main()
