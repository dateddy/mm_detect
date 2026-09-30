#!/usr/bin/env python3
"""Aggregate GossipCop runs into a comparison table (mean ± std over seeds).

Reads runs/index.csv (latest row per experiment and seed) and writes
runs/comparison.{csv,md,tex}.

Usage:
    python projects/gossipcop/scripts/compare.py
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from mmd_core.pipeline import runs_root
from mmd_core.tracking import latest_runs
from projects.gossipcop.scripts.run_experiments import EXPERIMENTS
from projects.gossipcop.scripts.train import prepare_config

METRICS = {
    "test_f1_macro": "F1-macro",
    "test_f1_binary": "F1 (fake)",
    "test_auc_roc": "AUC-ROC",
    "test_auc_pr": "AUC-PR",
    "test_accuracy": "Accuracy",
}
GROUP_ORDER = ["main", "modality", "component", "baselines"]


def experiment_groups() -> dict:
    """experiment name (as written in the index) -> (suite name, group)."""
    out = {}
    for name, (group, cfg) in EXPERIMENTS.items():
        out[prepare_config(cfg)[1]] = (name, group)
    return out


def build_table(runs: pd.DataFrame) -> pd.DataFrame:
    groups = experiment_groups()
    out = []
    for experiment, part in runs.groupby("experiment", sort=False):
        name, group = groups.get(experiment, (experiment, "other"))
        ok = part[part["status"] == "success"]
        entry = {"group": group, "name": name, "n_seeds": len(ok),
                 "status": "success" if len(ok) else part["status"].iloc[-1]}
        for col, label in METRICS.items():
            vals = ok[col].dropna().astype(float)
            entry[label] = (
                f"{vals.mean():.4f} ± {vals.std(ddof=1):.4f}" if len(vals) > 1
                else f"{vals.mean():.4f}" if len(vals) == 1 else "—"
            )
        out.append(entry)
    table = pd.DataFrame(out)
    table["group"] = pd.Categorical(table["group"], GROUP_ORDER + ["other"], ordered=True)
    return table.sort_values(["group", "name"]).reset_index(drop=True)


def main() -> int:
    root = runs_root(prepare_config("configs/base.yaml")[0])
    runs = latest_runs(root, status=None)
    if runs.empty:
        print(f"{root / 'index.csv'} is empty or missing; run run_experiments.py first")
        return 1
    table = build_table(runs)
    table.to_csv(root / "comparison.csv", index=False)
    cols = list(table.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    (root / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (root / "comparison.tex").write_text(table.to_latex(index=False), encoding="utf-8")
    print(table.to_string(index=False))
    print(f"\n-> {root}/comparison.{{csv,md,tex}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
