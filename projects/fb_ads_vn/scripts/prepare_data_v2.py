#!/usr/bin/env python3
"""Write data/processed_v2/{ads.csv,splits.csv,report.json} from the raw table.

    python projects/fb_ads_vn/scripts/prepare_data_v2.py
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT.parents[1]))

from projects.fb_ads_vn.adapter.table_v2 import build_splits, build_table, save_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", default=str(PROJECT_ROOT / "data/raw/ads_vietnam_clean.csv"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "data/processed_v2"))
    parser.add_argument("--seed", type=int, default=0, help="Seed of the page folds")
    args = parser.parse_args()

    table, report = build_table(pd.read_csv(args.raw, dtype={"id": str, "page_id": str}))
    splits = build_splits(table, args.seed)
    report["splits"] = {
        name: {part: {"ads": int(rows.sum()), "positive_rate": round(float(table.loc[rows, "label"].mean()), 3)}
               for part in ("train", "val", "test", "purged") if (rows := splits[name] == part).any()}
        for name in splits.columns.drop("id")
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "ads.csv", index=False)
    save_splits(splits, out)
    (out / "images.csv").unlink(missing_ok=True)  # belongs to the previous table
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
