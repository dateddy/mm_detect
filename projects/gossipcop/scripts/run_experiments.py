#!/usr/bin/env python3
"""Run the GossipCop experiment suite: main model, ablations and baselines x seeds.

Usage (from anywhere):
    python projects/gossipcop/scripts/run_experiments.py --all --seeds 42 43 44
    python projects/gossipcop/scripts/run_experiments.py --groups baselines --seeds 42
    python projects/gossipcop/scripts/run_experiments.py --names text_metadata metadata_only --dry-run --device cpu

Every run gets its own folder runs/<experiment>/s<seed>_<timestamp>/ and a row
in runs/index.csv (mmd_core/tracking.py). Runs whose ablation mode needs images
are indexed as "blocked" (not run) while data/processed/leakage_report.json
blocks image modalities. --skip-existing skips (experiment, seed) pairs whose
latest index row is a success. Dry runs go to runs/_dry_run/ and are not indexed.
"""

import argparse
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mmd_core.pipeline import runs_root
from mmd_core.tracking import latest_runs, record_skipped
from projects.gossipcop.adapter.leakage import IMAGE_MODES, load_report
from projects.gossipcop.scripts.train import prepare_config, train_config

EXPERIMENTS = {
    # name: (group, config path relative to projects/gossipcop/)
    "full":                  ("main",       "configs/model/multimodal.yaml"),
    "text_only":             ("modality",   "configs/model/text_only.yaml"),
    "image_only":            ("modality",   "configs/model/image_only.yaml"),
    "metadata_only":         ("modality",   "configs/model/metadata_only.yaml"),
    "text_image":            ("modality",   "configs/ablation/text_image_only.yaml"),
    "text_metadata":         ("modality",   "configs/ablation/text_metadata_only.yaml"),
    "image_metadata":        ("modality",   "configs/ablation/image_metadata_only.yaml"),
    "no_contrastive":        ("component",  "configs/ablation/no_contrastive.yaml"),
    "no_modality_dropout":   ("component",  "configs/ablation/no_modality_dropout.yaml"),
    "no_dropout":            ("component",  "configs/ablation/no_dropout.yaml"),
    "no_metadata_in_fusion": ("component",  "configs/ablation/no_metadata_in_fusion.yaml"),
    "no_attention":          ("component",  "configs/ablation/no_attention.yaml"),
    "no_gating":             ("component",  "configs/ablation/no_gating.yaml"),
    "baseline_tfidf_lr":     ("baselines",  "configs/baselines/tfidf_lr.yaml"),
    "baseline_tfidf_svm":    ("baselines",  "configs/baselines/tfidf_svm.yaml"),
    "baseline_text_cnn":     ("baselines",  "configs/baselines/text_cnn.yaml"),
    "baseline_text_only":    ("baselines",  "configs/baselines/text_only_bert.yaml"),
    "baseline_mdvt":         ("baselines",  "configs/baselines/mdvt.yaml"),
    "baseline_cbfake":       ("baselines",  "configs/baselines/cbfake.yaml"),
    "baseline_spotfake":     ("baselines",  "configs/baselines/spotfake.yaml"),
    "baseline_eann":         ("baselines",  "configs/baselines/eann.yaml"),
    "baseline_mvae":         ("baselines",  "configs/baselines/mvae.yaml"),
}
GROUPS = sorted({g for g, _ in EXPERIMENTS.values()})


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--all", action="store_true")
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=[])
    p.add_argument("--names", nargs="+", choices=sorted(EXPERIMENTS), default=[])
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--device", choices=["cpu", "cuda"], default=None)
    p.add_argument("--dry-run", action="store_true", help="2 batches x 2 epochs per run")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--continue-on-error", action="store_true")
    return p.parse_args()


def selected(args) -> list[str]:
    if args.all:
        return list(EXPERIMENTS)
    names = [n for n, (g, _) in EXPERIMENTS.items() if g in args.groups] + args.names
    return list(dict.fromkeys(names))


def main() -> int:
    args = parse_args()
    names = selected(args)
    if not names:
        print("Nothing selected: use --all, --groups or --names")
        return 2

    report = load_report(PROJECT_ROOT / "data" / "processed" / "leakage_report.json")
    if not report["passed"]:
        print("Leakage check failed, refusing to run: " + "; ".join(report["failures"]))
        return 1

    summary, failed = [], False
    for name in names:
        for seed in args.seeds:
            config, experiment = prepare_config(EXPERIMENTS[name][1], seed)
            root = runs_root(config)
            label = f"{experiment} s{seed}"

            if config["ablation_mode"] in IMAGE_MODES and not report["image_modalities_allowed"]:
                if not args.dry_run:
                    record_skipped(root, experiment, seed, config["ablation_mode"], "blocked",
                                   f"image modalities blocked: {report['image_rate_by_label']}")
                summary.append((label, "blocked", "image modalities blocked"))
                print(f"[BLOCKED] {label}")
                continue
            if args.skip_existing and not args.dry_run:
                done = latest_runs(root)
                if ((done["experiment"] == experiment) & (done["seed"] == seed)).any():
                    summary.append((label, "skipped", "already in runs/index.csv"))
                    print(f"[SKIP] {label}")
                    continue

            print(f"\n{'#' * 70}\n# {label}  ({EXPERIMENTS[name][1]})\n{'#' * 70}")
            try:
                result = train_config(config, experiment, args.device, args.dry_run)
                t = result["test_metrics"]
                summary.append((label, "success", f"F1={t['f1_macro']:.4f} AUC={t['auc_roc']:.4f}"))
                print(f"[DONE] {label}: F1-macro={t['f1_macro']:.4f} AUC={t['auc_roc']:.4f}")
            except Exception as e:  # the run folder and index already record the failure
                traceback.print_exc()
                summary.append((label, "failed", f"{type(e).__name__}: {e}"))
                failed = True
                if not args.continue_on_error:
                    break
        if failed and not args.continue_on_error:
            break

    print(f"\n{'=' * 70}")
    for label, status, info in summary:
        print(f"{status:8s} {label:40s} {info}")
    if not args.dry_run:
        print(f"Index -> {runs_root(prepare_config(EXPERIMENTS[names[0]][1])[0]) / 'index.csv'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
