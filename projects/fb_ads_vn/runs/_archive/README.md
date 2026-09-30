# Archive (FB Ads) — do not use for the paper

Moved here on 2026-09-30 when training outputs switched to one folder per run
(`runs/<experiment>/<run>/`, see `mmd_core/tracking.py`).

| Folder | What it is | Why it is archived |
|---|---|---|
| `invalid_2026-04-18/` | ablation outputs made before FIX_SESSION_01–06 | invalid (see its README_INVALID.md) |
| `legacy_2026-05-24/all_ablations.json` | aggregate written by the old `run_ablations.py` | superseded by `runs/index.csv`; **disagrees with the per-run results.json** (below) |
| `legacy_2026-05-24/metrics_all_runs_mixed.jsonl` | per-epoch val metrics of every run appended to one file without a run name | runs cannot be told apart |
| `aborted_text_only_2026-05-07/` | config + log of a run that stopped before its first checkpoint | no result |
| `error_analysis_figures_MOCK_DATA/` | figures + failure_modes.csv from `notebooks/04_error_analysis.ipynb` | **drawn from random mock predictions**: the notebook looked for `outputs/ablation_results/test/predictions.npy`, which nothing ever wrote, and silently fell back to `np.random` data (its saved output says "Proceeding with mock data", 100 merged rows) |
| `notebook_runtime_outputs/` | fallback copies written by notebook 03 when `outputs/` was not writable | duplicates |
| `stray_scripts_outputs_logs/` | logs written when scripts were run from `scripts/` | wrong location |

## The 2026-05-24 runs

They are kept as `runs/<ablation>/legacy_20260524/` (metrics.json, meta.json,
weights-only `checkpoints/best.pt`) with status `legacy` in `runs/index.csv`.
They predate commit 282c9a4 (test threshold taken from the last validation
epoch instead of the best checkpoint, `set_seed` never called) and must be
rerun (BRAIN/06_GPU_RUNBOOK.md §1).

The two copies of the same runs do not agree: same duration and best val AUC
for `full`, but test F1-macro 0.8305 in `all_ablations.json` vs 0.7954 in
`results.json`; for `text_only` val AUC 0.9354 vs 0.9654 and F1 0.806 vs 0.836
(both exactly 0.03 apart). One of the files was changed after the run.
`runs/*/legacy_20260524/metrics.json` holds the per-run results.json values.
