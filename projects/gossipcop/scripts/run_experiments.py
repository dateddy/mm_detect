#!/usr/bin/env python3
"""Run the GossipCop experiment suite: main model, ablations and baselines x seeds.

Usage (from anywhere):
    python projects/gossipcop/scripts/run_experiments.py --all --seeds 42 43 44
    python projects/gossipcop/scripts/run_experiments.py --groups baselines --seeds 42
    python projects/gossipcop/scripts/run_experiments.py --names text_metadata metadata_only --dry-run --device cpu

Runs whose ablation mode needs images are recorded as "blocked" (not run)
while data/processed/leakage_report.json blocks image modalities.
Per-run results: outputs/<run>/results.json; aggregate: outputs/results/all_runs.json
(merged by run name, so partial runs add to it).
--dry-run writes under outputs/dry_run/ and experiments/dry_run/ instead.
"""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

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

    results, failed = [], False
    for name in names:
        for seed in args.seeds:
            config, run = prepare_config(EXPERIMENTS[name][1], seed)
            if args.dry_run:  # keep pipeline checks away from real results
                config["paths"]["checkpoint_dir"] = str(Path(config["paths"]["checkpoint_dir"]) / "dry_run")
                config["output_dir"] = str(PROJECT_ROOT / "outputs" / "dry_run" / run)
            out_dir = Path(config["output_dir"])
            record = {"name": name, "group": EXPERIMENTS[name][0], "seed": seed, "run": run,
                      "mode": config["ablation_mode"], "config": EXPERIMENTS[name][1]}

            if config["ablation_mode"] in IMAGE_MODES and not report["image_modalities_allowed"]:
                results.append({**record, "status": "blocked",
                                "reason": f"image modalities blocked: {report['image_rate_by_label']}"})
                print(f"[BLOCKED] {run}")
                continue
            if args.skip_existing and (out_dir / "results.json").exists():
                results.append(json.loads((out_dir / "results.json").read_text(encoding="utf-8")))
                print(f"[SKIP] {run}")
                continue

            print(f"\n{'#' * 70}\n# {run}  ({record['config']})\n{'#' * 70}")
            t0 = time.time()
            try:
                result = train_config(config, run, args.device, args.dry_run)
                result.update(record, status="success", duration_seconds=time.time() - t0)
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "results.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
                results.append(result)
                t = result["test_metrics"]
                print(f"[DONE] {run}: F1-macro={t['f1_macro']:.4f} AUC={t['auc_roc']:.4f}")
            except Exception as e:
                traceback.print_exc()
                results.append({**record, "status": "failed", "error": f"{type(e).__name__}: {e}"})
                failed = True
                if not args.continue_on_error:
                    break
        if failed and not args.continue_on_error:
            break

    agg_dir = PROJECT_ROOT / "outputs" / ("dry_run" if args.dry_run else "") / "results"
    agg_dir.mkdir(parents=True, exist_ok=True)
    agg_path = agg_dir / "all_runs.json"
    # Merge by run name so a partial run (--names/--groups) keeps earlier rows.
    merged = {r["run"]: r for r in (json.loads(agg_path.read_text(encoding="utf-8")) if agg_path.exists() else [])}
    merged.update({r["run"]: r for r in results})
    agg_path.write_text(json.dumps(list(merged.values()), indent=2, default=str), encoding="utf-8")
    print(f"\n{'=' * 70}")
    for r in results:
        t = r.get("test_metrics", {})
        score = f"F1={t['f1_macro']:.4f} AUC={t['auc_roc']:.4f}" if t else r.get("reason", r.get("error", ""))
        print(f"{r['status']:8s} {r['run']:40s} {score}")
    print(f"Aggregate ({len(merged)} runs) -> {agg_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
