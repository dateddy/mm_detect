#!/usr/bin/env python3
"""Train one GossipCop configuration (main model, an ablation or a baseline).

Usage (from anywhere; relative config paths resolve against projects/gossipcop/):
    python projects/gossipcop/scripts/train.py --config configs/model/multimodal.yaml
    python projects/gossipcop/scripts/train.py --config configs/baselines/text_only_bert.yaml --seed 43
    python projects/gossipcop/scripts/train.py --config configs/ablation/text_metadata_only.yaml --dry_run --device cpu
    python projects/gossipcop/scripts/train.py --config configs/model/multimodal.yaml --resume runs/full/s42_20260930-101500

Each run writes one folder runs/<experiment>/s<seed>_<timestamp>/ and a row in
runs/index.csv (see mmd_core/tracking.py). Run prepare_data.py first. Modes
that need images are refused while the leakage report blocks image modalities.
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
    """Load a config, apply the seed, and return it with its experiment name (without the seed)."""
    config = load_project_config(config_path, PROJECT_ROOT)
    if seed is not None:
        config["data"]["random_seed"] = seed
    return config, config.get("experiment_name", Path(config_path).stem)


def data_files(config: dict) -> tuple:
    processed = Path(config["paths"]["processed_dir"])
    return (processed / "gossipcop.csv", processed / "metadata_scaler.pkl")


def train_config(config: dict, name: str, device=None, dry_run=False, resume=None) -> dict:
    arch = config.get("model", {}).get("architecture")
    if arch in CLASSICAL:
        return run_classical(config, name, dry_run=dry_run, data_files=data_files(config))
    is_baseline = arch is not None
    return run_experiment(
        config,
        build_datasets,
        experiment_name=name,
        device=device,
        dry_run=dry_run,
        resume=resume,
        verify=not is_baseline,
        model_builder=build_baseline if is_baseline else None,
        data_files=data_files(config),
    )


def resolve_resume(path: str | None) -> str | None:
    """Accept a run path relative to the CWD or to the project folder."""
    if path is None or Path(path).exists():
        return path
    return str(PROJECT_ROOT / path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None, help="Overrides data.random_seed")
    parser.add_argument("--experiment_name", default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--dry_run", action="store_true", help="2 batches x 2 epochs pipeline check")
    parser.add_argument("--resume", default=None, help="Run directory (or its checkpoints/last.pt) to continue")
    args = parser.parse_args()

    config, name = prepare_config(args.config, args.seed)
    result = train_config(config, args.experiment_name or name, args.device, args.dry_run,
                          resolve_resume(args.resume))
    test = result["test_metrics"]
    print(f"\n{name}: F1-macro={test['f1_macro']:.4f} AUC-ROC={test['auc_roc']:.4f} -> {result['run_dir']}")


if __name__ == "__main__":
    main()
