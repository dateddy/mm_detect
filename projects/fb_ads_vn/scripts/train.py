#!/usr/bin/env python3
"""End-to-end training for the Vietnamese Facebook Ads project.

Usage (from anywhere):
    python projects/fb_ads_vn/scripts/train.py --config configs/model/multimodal.yaml
    python projects/fb_ads_vn/scripts/train.py --config configs/base.yaml --dry_run --device cpu
    python projects/fb_ads_vn/scripts/train.py --config configs/model/multimodal.yaml --resume runs/multimodal_full/s42_20260930-101500

Relative config paths are resolved against projects/fb_ads_vn/. Each run writes
runs/<experiment>/s<seed>_<timestamp>/ and a row in runs/index.csv.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mmd_core.models import VALID_ABLATION_MODES
from mmd_core.pipeline import load_project_config, run_experiment
from projects.fb_ads_vn.adapter.builder import build_datasets


def parse_args():
    parser = argparse.ArgumentParser(description="Train multimodal misinformation detector end-to-end")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML file")
    parser.add_argument("--resume", type=str, default=None,
                        help="Run directory (or its checkpoints/last.pt) to continue after an interruption")
    parser.add_argument("--experiment_name", type=str, default=None,
                        help="Experiment name (default: experiment_name in the config, else the config file stem)")
    parser.add_argument("--seed", type=int, default=None, help="Overrides data.random_seed")
    parser.add_argument("--ablation_mode", type=str, default=None, choices=sorted(VALID_ABLATION_MODES),
                        help="Optional ablation mode override. Defaults to the value in the config file.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Run only 2 batches per epoch for 2 epochs to verify pipeline")
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"],
                        help="Device to use (default: cuda if available, else cpu)")
    return parser.parse_args()


def resolve_resume(path: str | None) -> str | None:
    """Accept a run path relative to the CWD or to the project folder."""
    if path is None or Path(path).exists():
        return path
    return str(PROJECT_ROOT / path)


def main():
    args = parse_args()
    config = load_project_config(args.config, PROJECT_ROOT)
    if args.ablation_mode is not None:
        config["ablation_mode"] = args.ablation_mode
    if args.seed is not None:
        config["data"]["random_seed"] = args.seed

    result = run_experiment(
        config,
        build_datasets,
        experiment_name=args.experiment_name or config.get("experiment_name", Path(args.config).stem),
        device=args.device,
        dry_run=args.dry_run,
        resume=resolve_resume(args.resume),
    )

    test = result["test_metrics"]
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Experiment: {result['experiment_name']} -> {result['run_dir']}")
    print(f"Best F1 (macro): {test['f1_macro']:.4f} | AUC-ROC: {test['auc_roc']:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
