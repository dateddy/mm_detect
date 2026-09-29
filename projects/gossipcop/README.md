# GossipCop project

GossipCop (FakeNewsNet, English entertainment news; 1 = fake, 0 = real) trained
with the shared `mmd_core` model, ablations and three baselines.

## Status of the data

| Source (`data.source`) | Text | Images | Metadata | Usable modes |
|---|---|---|---|---|
| `fakenewsnet_csv` (current) | titles only | **fake 0% / real 50%** → blocked | 8 title features + `log_tweet_count` | `text_only`, `metadata_only`, `text_metadata`, `baseline_text_only` |
| SpotFake+ multimodal (requested from the authors) | title + body | both classes | same features | everything |

The leakage gate (`adapter/leakage.py`) refuses every image mode while image
availability differs by more than 10 points between classes: with the current
crawl, "has an image" alone gives train AUC 0.75.

## Pipeline

```bash
# 1. Build data/processed/ (normalized table, split, features, scaler, leakage report)
python projects/gossipcop/scripts/prepare_data.py

# 2. One run (relative config paths resolve against projects/gossipcop/)
python projects/gossipcop/scripts/train.py --config configs/ablation/text_metadata_only.yaml --seed 42

# 3. Whole suite: main model, 12 ablations, 3 baselines x seeds (image modes are recorded as "blocked")
python projects/gossipcop/scripts/run_experiments.py --all --seeds 42 43 44

# 4. Table: mean ± std over seeds -> outputs/results/comparison.{csv,md,tex}
python projects/gossipcop/scripts/compare.py
```

`--dry-run --device cpu` on `train.py` / `run_experiments.py` checks the whole
pipeline in minutes; dry runs write under `outputs/dry_run/` and
`experiments/dry_run/`.

## What prepare_data.py does

1. **Convert** the source into the normalized table (`adapter/schema.py`).
2. **Group duplicates**: rows sharing a normalized title *or* a URL form one
   group (the raw release has 927 repeated titles and 1,448 repeated URLs).
3. **Drop contradictory groups**: groups whose rows carry both labels
   (356 rows in the raw release).
4. **Split** 70/15/15 with `StratifiedGroupKFold`: groups never cross splits,
   and the fake rate is ~23.7% in every split.
5. **Features** (`adapter/features.py`) on the original-case title: length,
   word count, caps ratio, `!?` ratio, quotes, lexical diversity, VADER
   sentiment and its magnitude, plus `log1p(tweet_count)` from the tweet-id list.
6. **Scaler**: `StandardScaler` fit on train only.
7. **Leakage report** (`data/processed/leakage_report.json`): hard failures
   (id/group/title across splits, constant feature) stop training. Image
   imbalance blocks image modes. Cross-split identical images and single
   features with AUC > 0.9 are reported as warnings.

## Adding the multimodal source

Write `adapter/converters/<name>.py` exposing `NAME` and
`convert(raw_dir, seed, ratios) -> (df, report)` that returns the columns in
`adapter/schema.py`. If the source ships an official split, keep it and still
assign `group_id` (see `adapter/splits.py`). Then set `data.source: <name>` and
`paths.raw_dir` / `paths.images_dir` in `configs/base.yaml` and re-run
`prepare_data.py`.

## Baselines

`baselines/models.py` ports TextOnly, MDVT and CB-Fake from the earlier
`fake_news_clean` project. They keep their original encoders (BERT, ResNet-50,
capsules) but now train with the shared Trainer (one-logit BCE, two-phase
freezing, early stopping on AUC and a threshold tuned on val), so every row of
the comparison table goes through the same training and evaluation code.
