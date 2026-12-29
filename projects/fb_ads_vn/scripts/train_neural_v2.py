#!/usr/bin/env python3
"""Fine-tune the methods of configs/v2/experiments.yaml on the version 2 splits.

    python projects/fb_ads_vn/scripts/train_neural_v2.py --methods text_bge experts --seeds 0 1 2

A (method, seed, split) that already has scores is skipped, so after an
interruption run the same command again. ``--dry-run`` trains on 64 ads for one
epoch and saves nothing.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT.parents[1]))

from mmd_core.tracking import git_state
from projects.fb_ads_vn.adapter.neural_v2 import load_encoders, resolve_config, train_and_score
from projects.fb_ads_vn.adapter.score_store import ScoreStore
from projects.fb_ads_vn.adapter.table_v2 import N_FOLDS, TEMPORAL, load_v2, split_rows

SPLITS = [f"fold{k}" for k in range(N_FOLDS)] + [TEMPORAL]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs/v2/experiments.yaml"))
    parser.add_argument("--data", default=str(PROJECT_ROOT / "data/processed_v2"))
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--splits", nargs="+", default=SPLITS[:-1], choices=SPLITS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    methods = yaml.safe_load(Path(args.config).read_text())
    unknown = [m for m in args.methods if m not in methods or m.startswith("_")]
    if unknown:
        parser.error(f"not in {args.config}: {unknown}")
    data, device = Path(args.data), torch.device(args.device)
    df, store = load_v2(data), ScoreStore(data / "predictions")

    for method in args.methods:
        config = resolve_config(methods[method])
        if "image" in config["inputs"] and "image_usable" not in df:
            parser.error(f"{method} needs pictures: run prepare_images_v2.py first")
        jobs = [(s, k) for s in args.seeds for k in args.splits if args.dry_run or not store.has(method, s, k)]
        if not jobs:
            print(f"{method}: all done")
            continue
        encoders = load_encoders(config)
        for seed, split in jobs[:1] if args.dry_run else jobs:
            print(f"{method} seed {seed} {split}", flush=True)
            started, rows = time.time(), split_rows(df, split)
            if args.dry_run:
                rng = np.random.default_rng(0)
                rows = tuple(np.sort(rng.choice(r, 64, replace=False)) for r in rows)
                config = {**config, "epochs": 1}
            p_val, p_test, info = train_and_score(
                df, rows, config, seed, device, data / "creatives", encoders, lambda m: print(m, flush=True))
            info.update(seconds=round(time.time() - started, 1), config=config, **git_state())
            if device.type == "cuda":
                info["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
                torch.cuda.reset_peak_memory_stats()
            print(f"    best epoch {info['best_epoch']}, {info['seconds']} s, "
                  f"peak GPU {info.get('peak_gpu_gb', 0)} GB", flush=True)
            if not args.dry_run:
                store.save(method, seed, split, df["id"], rows[1], rows[2], p_val, p_test)
                store.path(method, seed, split).with_suffix(".json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
