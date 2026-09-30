# GossipCop project

GossipCop (FakeNewsNet, English entertainment news; 1 = fake, 0 = real) trained
with the shared `mmd_core` model, ablations and three baselines.

## Status of the data

| Source (`data.source`) | Text | Images | Metadata | Usable modes |
|---|---|---|---|---|
| `fakenewsnet_csv` (current) | titles only | **fake 0% / real 50%** → blocked | 8 title features + `log_tweet_count` | `text_only`, `metadata_only`, `text_metadata`, and the text baselines (TF-IDF LR/SVM, Text-CNN, BERT+metadata) |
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

# 3. Whole suite: main model, 12 ablations, 9 baselines x seeds (image modes are recorded as "blocked")
python projects/gossipcop/scripts/run_experiments.py --all --seeds 42 43 44

# 4. Table: mean ± std over seeds -> runs/comparison.{csv,md,tex}
python projects/gossipcop/scripts/compare.py
```

Every run writes `runs/<experiment>/s<seed>_<timestamp>/` (config, meta,
history.csv, predictions, metrics.json, curves.png, train.log, checkpoints) and a
row in `runs/index.csv`; see `mmd_core/tracking.py`. An interrupted run continues
with `train.py --config ... --resume runs/<experiment>/<run>`.

`--dry-run --device cpu` on `train.py` / `run_experiments.py` checks the whole
pipeline in minutes; dry runs write under `runs/_dry_run/` and are not indexed.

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

| Config (`configs/baselines/`) | Model | Source of the spec | Mode |
|---|---|---|---|
| `tfidf_lr.yaml`, `tfidf_svm.yaml` | TF-IDF + LR / linear SVM | standard (`baselines/classical.py`, CPU) | text_only |
| `text_cnn.yaml` | Kim (2014) CNN-rand | paper | text_only |
| `text_only_bert.yaml` | BERT [CLS] + metadata MLP | earlier project | text_metadata |
| `spotfake.yaml` | SpotFake | official code (`shiivangii/SpotFake`) | text_image |
| `eann.yaml` | EANN⁻ (no event discriminator) | official code (`yaqingwang/EANN-KDD18`) | text_image |
| `mvae.yaml` | MVAE | official code (`dhruvkhattar/MVAE`) | text_image |
| `mdvt.yaml` | MDVT-MS (BERT + Swin-B, average fusion) | paper (full text) | text_image |
| `cbfake.yaml` | CB-Fake (BERT + CapsNet of Table 9, margin loss, 50-50 average) | paper (full text) | text_image |

Architectures and objectives follow the source; training is shared (one-logit
BCE, early stopping on val AUC, threshold tuned on val), so every row of the
comparison table goes through the same training and evaluation code. The
classical models use the same split, leakage gate and metric functions without
the Trainer. Every deviation and every choice a paper leaves open is listed in
`BRAIN/08_BASELINES_SPEC.md`.

A model can add its own objective terms (MVAE: reconstruction, KL, L2) by
returning `model_loss` in its output dict; `CombinedLoss` adds it to the total.
