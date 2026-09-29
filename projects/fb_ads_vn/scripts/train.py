#!/usr/bin/env python3
"""End-to-end training for the Vietnamese Facebook Ads project.

Usage (from anywhere):
    python projects/fb_ads_vn/scripts/train.py --config configs/model/multimodal.yaml
    python projects/fb_ads_vn/scripts/train.py --config configs/base.yaml --dry_run --device cpu

Relative config paths are resolved against projects/fb_ads_vn/.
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
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint to initialize the model from")
    parser.add_argument("--experiment_name", type=str, default=None,
                        help="Output sub-directory name (default: timestamp)")
    parser.add_argument("--ablation_mode", type=str, default=None, choices=sorted(VALID_ABLATION_MODES),
                        help="Optional ablation mode override. Defaults to the value in the config file.")
    parser.add_argument("--dry_run", action="store_true",
                        help="Run only 2 batches per epoch for 2 epochs to verify pipeline")
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"],
                        help="Device to use (default: cuda if available, else cpu)")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_project_config(args.config, PROJECT_ROOT)
    if args.ablation_mode is not None:
        config["ablation_mode"] = args.ablation_mode

    result = run_experiment(
        config,
        build_datasets,
        experiment_name=args.experiment_name,
        device=args.device,
        dry_run=args.dry_run,
        resume=args.resume,
    )

    test = result["test_metrics"]
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Experiment: {result['experiment_name']}")
    print(f"Best F1 (macro): {test['f1_macro']:.4f} | AUC-ROC: {test['auc_roc']:.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
