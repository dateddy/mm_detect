#!/usr/bin/env python3
"""Aggregate GossipCop runs into a comparison table (mean ± std over seeds).

Reads outputs/results/all_runs.json written by run_experiments.py and writes
outputs/results/comparison.{csv,md,tex}.

Usage:
    python projects/gossipcop/scripts/compare.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "outputs" / "results"

METRICS = {
    "f1_macro": "F1-macro",
    "f1_binary": "F1 (fake)",
    "auc_roc": "AUC-ROC",
    "auc_pr": "AUC-PR",
    "accuracy": "Accuracy",
}
GROUP_ORDER = ["main", "modality", "component", "baselines"]


def build_table(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for r in runs:
        row = {"name": r["name"], "group": r["group"], "seed": r["seed"], "status": r["status"]}
        row.update({m: r.get("test_metrics", {}).get(m) for m in METRICS})
        rows.append(row)
    df = pd.DataFrame(rows)

    out = []
    for (group, name), part in df.groupby(["group", "name"], sort=False):
        ok = part[part["status"] == "success"]
        entry = {"group": group, "name": name, "n_seeds": len(ok),
                 "status": "success" if len(ok) else part["status"].iloc[0]}
        for m, label in METRICS.items():
            vals = ok[m].dropna().astype(float)
            entry[label] = (
                f"{vals.mean():.4f} ± {vals.std(ddof=1):.4f}" if len(vals) > 1
                else f"{vals.mean():.4f}" if len(vals) == 1 else "—"
            )
        out.append(entry)
    table = pd.DataFrame(out)
    table["group"] = pd.Categorical(table["group"], GROUP_ORDER, ordered=True)
    return table.sort_values(["group", "name"]).reset_index(drop=True)


def main() -> int:
    path = RESULTS / "all_runs.json"
    if not path.exists():
        print(f"{path} not found; run run_experiments.py first")
        return 1
    table = build_table(json.loads(path.read_text(encoding="utf-8")))
    table.to_csv(RESULTS / "comparison.csv", index=False)
    cols = list(table.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    (RESULTS / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (RESULTS / "comparison.tex").write_text(table.to_latex(index=False), encoding="utf-8")
    print(table.to_string(index=False))
    print(f"\n-> {RESULTS}/comparison.{{csv,md,tex}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
