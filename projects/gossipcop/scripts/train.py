#!/usr/bin/env python3
"""Train one GossipCop configuration (main model, an ablation or a baseline).

Usage (from anywhere; relative config paths resolve against projects/gossipcop/):
    python projects/gossipcop/scripts/train.py --config configs/model/multimodal.yaml
    python projects/gossipcop/scripts/train.py --config configs/baselines/text_only_bert.yaml --seed 43
    python projects/gossipcop/scripts/train.py --config configs/ablation/text_metadata_only.yaml --dry_run --device cpu

Run prepare_data.py first. Modes that need images are refused while the
leakage report blocks image modalities.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mmd_core.pipeline import load_project_config, run_experiment
from projects.gossipcop.adapter.builder import build_datasets
from projects.gossipcop.baselines import build_baseline
from projects.gossipcop.baselines.classical import CLASSICAL, run_classical


def prepare_config(config_path: str, seed: int | None = None) -> tuple[dict, str]:
    """Load a config, apply the seed, and return it with its experiment name."""
    config = load_project_config(config_path, PROJECT_ROOT)
    name = config.get("experiment_name", Path(config_path).stem)
    if seed is not None:
        config["data"]["random_seed"] = seed
        name = f"{name}_s{seed}"
        if "output_dir" in config:
            config["output_dir"] = f"{config['output_dir']}_s{seed}"
    return config, name


def train_config(config: dict, name: str, device=None, dry_run=False) -> dict:
    arch = config.get("model", {}).get("architecture")
    if arch in CLASSICAL:
        return run_classical(config, name, dry_run=dry_run)
    is_baseline = arch is not None
    return run_experiment(
        config,
        build_datasets,
        experiment_name=name,
        device=device,
        dry_run=dry_run,
        verify=not is_baseline,
        model_builder=build_baseline if is_baseline else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None, help="Overrides data.random_seed; suffixes outputs with _s<seed>")
    parser.add_argument("--experiment_name", default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--dry_run", action="store_true", help="2 batches x 2 epochs pipeline check")
    args = parser.parse_args()

    config, name = prepare_config(args.config, args.seed)
    result = train_config(config, args.experiment_name or name, args.device, args.dry_run)
    test = result["test_metrics"]
    print(f"\n{result['experiment_name']}: F1-macro={test['f1_macro']:.4f} AUC-ROC={test['auc_roc']:.4f}")


if __name__ == "__main__":
    main()
