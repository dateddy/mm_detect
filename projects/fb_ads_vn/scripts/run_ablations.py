#!/usr/bin/env python3
"""

Run ablation studies sequentially with sanity checks.

Usage (from the repo root):
    # Run all ablations
    python projects/fb_ads_vn/scripts/run_ablations.py --all

    # Run specific ablations
    python projects/fb_ads_vn/scripts/run_ablations.py --modes text_only image_only metadata_only

    # Pipeline check only (2 batches x 2 epochs each)
    python projects/fb_ads_vn/scripts/run_ablations.py --all --smoke-test

    # Skip ablations whose latest runs/index.csv row is a success
    python projects/fb_ads_vn/scripts/run_ablations.py --all --skip-existing

    # Run on specific GPU
    CUDA_VISIBLE_DEVICES=0 python projects/fb_ads_vn/scripts/run_ablations.py --all

Each ablation writes runs/<mode>/s<seed>_<timestamp>/ plus a row in
runs/index.csv (mmd_core/tracking.py); smoke tests go to runs/_dry_run/.
Tables: scripts/aggregate_results.py.
"""
import argparse
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import List, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mmd_core.pipeline import load_project_config, run_experiment, runs_root
from mmd_core.tracking import latest_runs
from projects.fb_ads_vn.adapter.builder import build_datasets

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")

# Mapping: ablation name -> config path (relative to projects/fb_ads_vn/)
ABLATION_CONFIGS = {
    "full":                     "configs/model/multimodal.yaml",
    "text_only":                "configs/model/text_only.yaml",
    "image_only":               "configs/model/image_only.yaml",
    "metadata_only":            "configs/model/metadata_only.yaml",
    "text_image":               "configs/ablation/text_image_only.yaml",
    "text_metadata":            "configs/ablation/text_metadata_only.yaml",
    "image_metadata":           "configs/ablation/image_metadata_only.yaml",
    "no_contrastive":           "configs/ablation/no_contrastive.yaml",
    "no_modality_dropout":      "configs/ablation/no_modality_dropout.yaml",
    "no_dropout":               "configs/ablation/no_dropout.yaml",
    "no_metadata_in_fusion":     "configs/ablation/no_metadata_in_fusion.yaml",
    "no_attention":             "configs/ablation/no_attention.yaml",
    "no_gating":                "configs/ablation/no_gating.yaml",
}

# Order matters: cheapest ablations first to fail fast on bugs
RECOMMENDED_ORDER = [
    "metadata_only",            # smallest, fastest, catches data leakage early
    "text_only",                # ~135M params
    "image_only",               # ~86M params
    "text_metadata",
    "image_metadata",
    "text_image",
    "no_contrastive",
    "no_modality_dropout",
    "no_dropout",
    "no_metadata_in_fusion",
    "no_attention",
    "no_gating",
    "full",                     # full model last (longest)
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run ablation studies")
    parser.add_argument("--all", action="store_true",
                        help="Run all ablations in RECOMMENDED_ORDER")
    parser.add_argument("--modes", nargs="+", default=None,
                        choices=list(ABLATION_CONFIGS.keys()),
                        help="Specific ablation modes to run")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Pipeline check: 2 batches per epoch, 2 epochs per ablation")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip ablations whose latest runs/index.csv row is a success")
    parser.add_argument("--max-epochs", type=int, default=None,
                        help="Override max_epochs in all configs (e.g., for quick experiments)")
    parser.add_argument("--continue-on-error", action="store_true",
                        help="Continue running other ablations if one crashes")
    return parser.parse_args()


def run_single_ablation(
    mode: str,
    config_path: str,
    smoke_test: bool = False,
    max_epochs_override: Optional[int] = None,
) -> Dict:
    """Run training for a single ablation and return final metrics."""
    print(f"\n{'#' * 70}")
    print(f"# RUNNING ABLATION: {mode}")
    print(f"# Config: {config_path}")
    print(f"{'#' * 70}\n")

    start_time = time.time()
    try:
        config = load_project_config(config_path, PROJECT_ROOT)
        config.setdefault("ablation_mode", mode)
        if max_epochs_override is not None and not smoke_test:
            config["training"]["max_epochs"] = max_epochs_override

        result = run_experiment(
            config,
            build_datasets,
            experiment_name=mode,
            dry_run=smoke_test,
            verify=True,
            data_files=_data_files(config),
        )
        duration = time.time() - start_time
        test_f1 = result["test_metrics"].get("f1_macro")
        test_f1_str = f"{test_f1:.4f}" if isinstance(test_f1, (int, float)) else "N/A"
        print(f"\n[DONE] {mode} finished in {duration / 60:.1f} min. "
              f"Test F1-macro = {test_f1_str} -> {result['run_dir']}")
        return {**result, "mode": mode}

    except Exception as e:  # the run folder and runs/index.csv already record the failure
        print(f"\n[TRAINING FAILED] {mode}: {e}")
        traceback.print_exc()
        return {
            "mode": mode,
            "status": "failed",
            "error": str(e),
            "duration_seconds": time.time() - start_time,
        }


def _data_files(config: dict) -> tuple:
    processed = Path(config["paths"]["processed_dir"])
    return tuple(processed / f"{split}.csv" for split in ("train", "val", "test")) + (
        Path(config["paths"]["metadata_scaler"]),)


def main():
    args = parse_args()
    
    # Determine which modes to run
    if args.all:
        modes = RECOMMENDED_ORDER
    elif args.modes:
        modes = args.modes
    else:
        print("ERROR: Must specify --all or --modes")
        sys.exit(1)
    
    
    print(f"\n{'=' * 70}")
    print(f"ABLATION STUDY RUN")
    print(f"{'=' * 70}")
    print(f"Modes to run:    {modes}")
    print(f"Smoke test:      {args.smoke_test}")
    print(f"Max epochs:      {args.max_epochs or '(from config)'}")
    print(f"Skip existing:   {args.skip_existing}")
    print(f"Continue on err: {args.continue_on_error}")
    print(f"{'=' * 70}\n")
    
    root = runs_root(load_project_config("configs/base.yaml", PROJECT_ROOT))
    all_results = []

    for mode in modes:
        if mode not in ABLATION_CONFIGS:
            print(f"[SKIP] Unknown mode: {mode}")
            continue
        
        config_path = ABLATION_CONFIGS[mode]
        
        # Skip if already done
        if args.skip_existing and not args.smoke_test:
            done = latest_runs(root)
            if (done["experiment"] == mode).any():
                print(f"[SKIP-EXISTING] {mode}: already a successful run in {root / 'index.csv'}")
                continue

        # Run the ablation
        try:
            result = run_single_ablation(
                mode=mode,
                config_path=config_path,
                smoke_test=args.smoke_test,
                max_epochs_override=args.max_epochs,
            )
            all_results.append(result)
        except Exception as e:
            print(f"\n[FATAL ERROR] {mode}: {e}")
            traceback.print_exc()
            if not args.continue_on_error:
                print("Aborting. Use --continue-on-error to skip failures.")
                sys.exit(1)
            all_results.append({
                "mode": mode,
                "status": "fatal_error",
                "error": str(e),
            })
    
    print(f"\n{'=' * 70}")
    print("ALL ABLATIONS COMPLETE")
    if not args.smoke_test:
        print(f"Run index: {root / 'index.csv'}  (tables: scripts/aggregate_results.py)")
    print(f"{'=' * 70}\n")

    # Print summary table
    print_summary_table(all_results)


def print_summary_table(results: List[Dict]):
    """Print a markdown-formatted summary table to stdout."""
    print("| Ablation Mode | Status | Total Params | Trainable | Test F1-macro | Test AUC |")
    print("|---|---|---|---|---|---|")
    for r in results:
        if r.get("status") != "success":
            print(f"| {r['mode']} | {r.get('status', '?')} | - | - | - | - |")
            continue
        
        v = r.get("verification", {})
        t = r.get("test_metrics", {})
        print(f"| {r['mode']} | OK | {v.get('total_params', 0):,} | "
              f"{v.get('trainable_params', 0):,} | "
              f"{t.get('f1_macro', 0):.4f} | {t.get('auc_roc', 0):.4f} |")


if __name__ == "__main__":
    main()
