"""Dataset-agnostic experiment pipeline shared by every project.

A project only supplies a dataset builder with this signature::

    def build_datasets(config, tokenizer, image_transforms):
        return train_dataset, val_dataset, test_dataset, train_labels

Each dataset must yield samples that follow ``mmd_core/data/contract.py`` and
``train_labels`` is a 1-D array of 0/1 labels of the training split. Everything
else (tokenizer, transforms, loaders, model, loss, trainer, threshold tuning,
test evaluation, result files) lives here so all projects train identically.
"""

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torchvision.transforms as transforms
import yaml
from torch.utils.data import DataLoader

from mmd_core.data.collate import collate_fn
from mmd_core.data.contract import validate_sample
from mmd_core.losses.combined_loss import CombinedLoss
from mmd_core.models import build_model, expected_head_param_range
from mmd_core.training.trainer import Trainer
from mmd_core.utils.config import deep_merge_dicts
from mmd_core.utils.logger import get_logger
from mmd_core.utils.seed import set_seed

DatasetBuilder = Callable[[dict, Any, dict], Tuple[Any, Any, Any, np.ndarray]]
ModelBuilder = Callable[[dict], torch.nn.Module]

MODES_WITH_TEXT = {
    "full", "full_no_contrastive", "full_no_modality_dropout",
    "full_no_dropout", "full_no_metadata_in_fusion",
    "full_no_attention", "full_no_gating",
    "text_only", "text_image", "text_metadata",
}

EXPECTED_MODALITIES = {
    "full":                       (True, True, True),
    "full_no_contrastive":        (True, True, True),
    "full_no_modality_dropout":   (True, True, True),
    "full_no_dropout":            (True, True, True),
    "full_no_metadata_in_fusion": (True, True, True),
    "full_no_attention":          (True, True, True),
    "full_no_gating":             (True, True, True),
    "text_only":                  (True, False, False),
    "image_only":                 (False, True, False),
    "metadata_only":              (False, False, True),
    "text_image":                 (True, True, False),
    "text_metadata":              (True, False, True),
    "image_metadata":             (False, True, True),
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================================
# Config
# ============================================================================

def load_project_config(config_path: str | Path, project_root: str | Path) -> dict:
    """
    Load ``<project_root>/configs/base.yaml`` merged with ``config_path``.

    Relative ``config_path`` values are resolved against ``project_root``.
    All entries of ``config["paths"]`` and a top-level ``output_dir`` are made
    absolute relative to ``project_root`` so runs do not depend on the CWD.
    """
    project_root = Path(project_root).resolve()
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = project_root / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    base_path = project_root / "configs" / "base.yaml"
    with open(base_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    if config_path.resolve() != base_path.resolve():
        with open(config_path, "r", encoding="utf-8") as f:
            config = deep_merge_dicts(config, yaml.safe_load(f) or {})

    return resolve_paths(config, project_root)


def resolve_paths(config: dict, project_root: str | Path) -> dict:
    """Make ``config['paths']`` values and ``config['output_dir']`` absolute."""
    project_root = Path(project_root).resolve()

    def _abs(value: str) -> str:
        p = Path(value)
        return str(p if p.is_absolute() else project_root / p)

    for key, value in list(config.get("paths", {}).items()):
        if isinstance(value, str):
            config["paths"][key] = _abs(value)
    if isinstance(config.get("output_dir"), str):
        config["output_dir"] = _abs(config["output_dir"])
    return config


# ============================================================================
# Building blocks
# ============================================================================

class LimitedDataLoader:
    """Wrapper around DataLoader that limits the number of batches per epoch."""

    def __init__(self, dataloader, limit: int = 2):
        self.dataloader = dataloader
        self.limit = limit
        self.dataset = dataloader.dataset

    def __iter__(self):
        for i, batch in enumerate(self.dataloader):
            if i >= self.limit:
                break
            yield batch

    def __len__(self):
        return min(self.limit, len(self.dataloader))


def build_tokenizer(config: dict):
    """Return the text tokenizer, or None when the ablation mode has no text."""
    if config.get("ablation_mode", "full") not in MODES_WITH_TEXT:
        return None
    from transformers import AutoTokenizer

    # No local_files_only: a cached snapshot can hold weights without vocab
    # files, and PhoBERT then fails deep inside its tokenizer. Offline runs are
    # controlled with HF_HUB_OFFLINE=1 instead.
    return AutoTokenizer.from_pretrained(config["model"]["text_model_name"])


def build_image_transforms(image_size: int = 224) -> Dict[str, transforms.Compose]:
    """ImageNet-normalized transforms; horizontal flip augmentation on train only."""
    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return {
        "train": transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]),
        "val": eval_tf,
        "test": eval_tf,
    }


def build_dataloaders(train_ds, val_ds, test_ds, config: dict, device: torch.device):
    batch_size = config["training"].get("batch_size", 32)
    num_workers = config.get("data", {}).get("num_workers", 2)
    pin_memory = config.get("data", {}).get("pin_memory", False) and device.type == "cuda"

    def _loader(ds, shuffle):
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    return _loader(train_ds, True), _loader(val_ds, False), _loader(test_ds, False)


def compute_pos_weight(train_labels) -> float:
    """BCE pos_weight = n_negative / n_positive of the training split."""
    labels = np.asarray(train_labels).astype(int)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0:
        raise ValueError("No positive labels in training data")
    if n_neg == 0:
        raise ValueError("No negative labels in training data")
    return float(n_neg / n_pos)


def build_loss(config: dict, pos_weight: float) -> CombinedLoss:
    loss_cfg = config["loss"]
    return CombinedLoss(
        class_weights=None,
        pos_weight=pos_weight,
        contrastive_lambda=loss_cfg.get("contrastive_lambda", 0.1),
        contrastive_temperature_init=loss_cfg.get("contrastive_temperature_init", 0.07),
        label_smoothing=loss_cfg.get("label_smoothing", 0.0),
        cls_loss_type=loss_cfg.get("cls_loss_type", "bce"),
        focal_alpha=loss_cfg.get("focal_alpha", 0.5),
        focal_gamma=loss_cfg.get("focal_gamma", 2.0),
        focal_gamma_pos=loss_cfg.get("focal_gamma_pos", 1.0),
        focal_gamma_neg=loss_cfg.get("focal_gamma_neg", 4.0),
        focal_clip=loss_cfg.get("focal_clip", 0.05),
        ablation_mode=config.get("ablation_mode", "full"),
        aux_lambda=loss_cfg.get("aux_lambda", 0.1),
    )


def verify_model_construction(config: dict, model: torch.nn.Module) -> dict:
    """Check parameter count and present branches match the ablation mode."""
    mode = config["ablation_mode"]
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    n_encoders = sum(
        p.numel()
        for enc in (getattr(model, "text_encoder", None), getattr(model, "image_encoder", None))
        if enc is not None
        for p in enc.parameters()
    )
    n_head = n_total - n_encoders
    lo, hi = expected_head_param_range(mode)
    if not (lo <= n_head <= hi):
        raise RuntimeError(
            f"[VERIFICATION FAILED] Mode '{mode}' has {n_head:,} non-encoder params, "
            f"expected in [{lo:,}, {hi:,}]. Check mmd_core/models/factory.py."
        )

    has_text = getattr(model, "text_encoder", None) is not None
    has_image = getattr(model, "image_encoder", None) is not None
    has_meta = getattr(model, "metadata_encoder", None) is not None
    expected = EXPECTED_MODALITIES.get(mode)
    if expected != (has_text, has_image, has_meta):
        raise RuntimeError(
            f"[VERIFICATION FAILED] Mode '{mode}' has modalities (T={has_text}, "
            f"I={has_image}, M={has_meta}) but expected {expected}."
        )

    print(f"[VERIFY] mode='{mode}' OK: {n_total:,} total, {n_train:,} trainable, "
          f"modalities=(T={has_text}, I={has_image}, M={has_meta})")
    return {
        "mode": mode,
        "total_params": n_total,
        "head_params": n_head,
        "trainable_params": n_train,
        "has_text": has_text,
        "has_image": has_image,
        "has_metadata": has_meta,
    }


# ============================================================================
# End-to-end run
# ============================================================================

def run_experiment(
    config: dict,
    build_datasets: DatasetBuilder,
    experiment_name: Optional[str] = None,
    device: Optional[str] = None,
    dry_run: bool = False,
    resume: Optional[str] = None,
    verify: bool = False,
    model_builder: Optional[ModelBuilder] = None,
) -> dict:
    """
    Train one configuration and evaluate the best checkpoint on the test split.

    The decision threshold is tuned on the validation split *with the best
    checkpoint loaded* and then applied unchanged to the test split.

    Args:
        config: Fully merged config (see ``load_project_config``).
        build_datasets: Project-specific dataset builder (see module docstring).
        experiment_name: Output sub-directory name; defaults to a timestamp.
        device: "cpu" or "cuda"; defaults to cuda when available.
        dry_run: Limit to 2 batches per epoch and 2 epochs to check the pipeline.
        resume: Optional checkpoint path to initialize the model from.
        verify: Run ``verify_model_construction`` before training (mmd_core models only).
        model_builder: Builds the model from the config; defaults to
            ``mmd_core.models.build_model``. Projects pass their own for baselines,
            which must expose the Trainer interface (see mmd_core/training/optim.py).

    Returns:
        Result dict with verification, best validation metric and test metrics.
    """
    from mmd_core.evaluation.metrics import log_metrics_to_file, print_classification_report
    from mmd_core.models.full_model import model_summary
    from mmd_core.utils.checkpoint import load_checkpoint

    config.setdefault("ablation_mode", "full")
    if experiment_name is None:
        experiment_name = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # ---- Output directories -------------------------------------------------
    experiment_dir = Path(config["paths"].get("checkpoint_dir", "experiments")) / experiment_name
    log_dir = experiment_dir / "logs"
    results_dir = experiment_dir / "results"
    for d in (experiment_dir / "checkpoints", log_dir, results_dir):
        d.mkdir(parents=True, exist_ok=True)

    set_seed(config["data"].get("random_seed", 42))
    logger = get_logger(__name__, log_file=log_dir / "training.log")
    logger.info("=" * 80)
    logger.info(f"EXPERIMENT: {experiment_name} | ablation_mode={config['ablation_mode']}")
    logger.info("=" * 80)

    torch_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info(f"Device: {torch_device}")

    # ---- Data ---------------------------------------------------------------
    tokenizer = build_tokenizer(config)
    image_transforms = build_image_transforms(config["model"].get("image_size", 224))
    train_ds, val_ds, test_ds, train_labels = build_datasets(config, tokenizer, image_transforms)
    validate_sample(val_ds[0], config["ablation_mode"])
    logger.info(f"Dataset sizes: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

    pos_weight = compute_pos_weight(train_labels)
    actual_pos_rate = float(np.asarray(train_labels).mean())
    config["data"]["estimated_pos_rate"] = actual_pos_rate
    logger.info(f"BCE pos_weight (n_neg/n_pos): {pos_weight:.4f}")
    logger.info(f"Classifier prior initialized from train pos_rate: {actual_pos_rate:.4f}")

    train_loader, val_loader, test_loader = build_dataloaders(
        train_ds, val_ds, test_ds, config, torch_device
    )
    if dry_run:
        logger.info("DRY RUN: 2 batches per epoch, 2 epochs")
        # Seeded shuffle of val/test so 2 batches hold both classes even when the
        # split files are ordered by label or page (AUC is undefined otherwise).
        gen = torch.Generator().manual_seed(0)
        val_loader = DataLoader(val_ds, batch_size=val_loader.batch_size, shuffle=True,
                                generator=gen, collate_fn=collate_fn, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=test_loader.batch_size, shuffle=True,
                                 generator=gen, collate_fn=collate_fn, num_workers=0)
        train_loader = LimitedDataLoader(train_loader, limit=2)
        val_loader = LimitedDataLoader(val_loader, limit=2)
        test_loader = LimitedDataLoader(test_loader, limit=2)
        config["training"]["max_epochs"] = 2
        config["training"]["patience"] = 1
    logger.info(
        f"DataLoader sizes: train={len(train_loader)}, val={len(val_loader)}, test={len(test_loader)}"
    )

    with open(experiment_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # ---- Model + loss -------------------------------------------------------
    model = (model_builder or build_model)(config)
    model.to(torch_device)
    verification = verify_model_construction(config, model) if verify else None
    try:
        logger.info("\n" + model_summary(model))
    except Exception as e:  # unimodal/bimodal models lack some summary fields
        logger.warning(f"Could not generate model summary: {e}")

    loss_fn = build_loss(config, pos_weight)

    if resume:
        logger.info(f"Resuming from checkpoint: {resume}")
        state_dict, _ = load_checkpoint(resume)
        model.load_state_dict(state_dict)

    # ---- Train --------------------------------------------------------------
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        config=config,
        device=torch_device,
        experiment_name=experiment_name,
        logger_obj=logger,
    )
    trainer.train()

    if trainer.best_checkpoint_path is None:
        raise RuntimeError(
            "Trainer ended without recording a best checkpoint. "
            "Check that early_stopping_metric matches a key in val_metrics dict."
        )

    # ---- Evaluate best checkpoint ------------------------------------------
    load_checkpoint(trainer.best_checkpoint_path, trainer.model)
    val_metrics = trainer.evaluate(val_loader, split="val")  # sets the tuned threshold
    test_metrics = trainer.evaluate(test_loader, split="test")
    test_metrics["threshold"] = test_metrics["best_threshold"]

    with open(results_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    try:
        log_metrics_to_file(test_metrics, epoch=-1, split="test", log_dir=results_dir)
    except Exception as e:
        logger.warning(f"Could not log metrics to file: {e}")

    try:
        trainer.analyze_sample_gates(val_loader, save_path=results_dir / "sample_gate_analysis.npz")
    except Exception as e:
        logger.warning(f"Could not run sample gate analysis: {e}")

    result = {
        "mode": config["ablation_mode"],
        "experiment_name": experiment_name,
        "status": "success",
        "verification": verification,
        "best_val_metrics": {
            "best_metric": trainer.best_metric,
            "best_checkpoint": str(trainer.best_checkpoint_path),
        },
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "best_epoch": trainer.best_epoch,
    }
    with open(results_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)

    logger.info(
        f"TEST | F1-macro={test_metrics['f1_macro']:.4f} | AUC-ROC={test_metrics['auc_roc']:.4f} "
        f"| threshold={test_metrics['threshold']:.3f} | results -> {results_dir}"
    )
    return result
