#!/usr/bin/env python3
"""Build data/processed/ for the GossipCop project and run the leakage checks.

Steps: source converter -> duplicate groups + group-stratified split ->
metadata features -> StandardScaler fit on train -> leakage report.

Usage (from anywhere):
    python projects/gossipcop/scripts/prepare_data.py
    python projects/gossipcop/scripts/prepare_data.py --config configs/base.yaml

Outputs in paths.processed_dir:
    gossipcop.csv, metadata_scaler.pkl, conversion_report.json, leakage_report.json
Exit code 1 when a hard leakage check fails.
"""

import argparse
import importlib
import json
import pickle
import sys
from pathlib import Path

from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mmd_core.pipeline import load_project_config
from projects.gossipcop.adapter import schema
from projects.gossipcop.adapter.features import add_features
from projects.gossipcop.adapter.leakage import run_checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()

    config = load_project_config(args.config, PROJECT_ROOT)
    data_cfg, paths = config["data"], config["paths"]
    processed = Path(paths["processed_dir"])
    processed.mkdir(parents=True, exist_ok=True)

    converter = importlib.import_module(f"projects.gossipcop.adapter.converters.{data_cfg['source']}")
    df, conversion = converter.convert(
        paths["raw_dir"],
        seed=data_cfg.get("split_seed", 42),
        ratios=(data_cfg["train_split"], data_cfg["val_split"], data_cfg["test_split"]),
    )
    schema.validate(df)

    df, available = add_features(df)
    features = config["metadata_features"]
    unknown = [f for f in features if f not in available]
    if unknown:
        raise ValueError(f"config metadata_features {unknown} not produced for source "
                         f"'{data_cfg['source']}'; available: {available}")

    scaler = StandardScaler().fit(df.loc[df["split"] == "train", features].astype(float))
    with open(processed / "metadata_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    df.to_csv(processed / "gossipcop.csv", index=False)

    report = run_checks(df, features, paths["images_dir"])
    with open(processed / "conversion_report.json", "w", encoding="utf-8") as f:
        json.dump(conversion, f, indent=2)
    with open(processed / "leakage_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(conversion, indent=2))
    print(f"\nSplits: {json.dumps(report['splits'])}")
    print(f"Image rate by label: {report['image_rate_by_label']} "
          f"-> image modalities {'ALLOWED' if report['image_modalities_allowed'] else 'BLOCKED'}")
    for w in report["warnings"]:
        print(f"[WARN] {w}")
    for e in report["failures"]:
        print(f"[FAIL] {e}")
    print(f"\n{'PASSED' if report['passed'] else 'FAILED'} -> {processed}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
