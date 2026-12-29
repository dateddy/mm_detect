#!/usr/bin/env bash
# The whole version 2 study on one GPU. Safe to stop and start again: what has
# scores is skipped.
#
#   bash projects/fb_ads_vn/scripts/run_gpu_v2.sh check   # minutes: every model loads and trains a little
#   bash projects/fb_ads_vn/scripts/run_gpu_v2.sh pilot   # seed 0 of the methods that decide whether to go on
#   bash projects/fb_ads_vn/scripts/run_gpu_v2.sh full    # all methods, seeds 0-2, and the temporal split
#   bash projects/fb_ads_vn/scripts/run_gpu_v2.sh table   # only the tables
#
# IMAGES=<folder of screenshots> (default data/raw/ad_images)
# VLM_BATCH=1 VLM_ACCUMULATE=16 for a 24 GB card
set -euo pipefail
cd "$(dirname "$0")/../../.."
S=projects/fb_ads_vn/scripts
DATA=projects/fb_ads_vn/data/processed_v2
IMAGES=${IMAGES:-projects/fb_ads_vn/data/raw/ad_images}
VLM="--batch-size ${VLM_BATCH:-4} --accumulate ${VLM_ACCUMULATE:-4}"
export TOKENIZERS_PARALLELISM=false

PILOT="text_bge image_siglip meta_mlp joint_concat experts"
ALL="$PILOT text_visobert text_xlmr joint_max joint_gmu joint_eann experts_no_own_loss experts_no_dropout experts_no_image"

prepare() {
  [ -f $DATA/ads.csv ] || python $S/prepare_data_v2.py
  [ -f $DATA/images.csv ] || python $S/prepare_images_v2.py --images "$IMAGES"
}

tables() {
  # The combinations were fixed before any GPU result: one expert per modality,
  # equal weights. full_v2 is the proposed system.
  local combine="cpu_text_meta=text_char+meta_rf" options="--split $1"
  if compgen -G "$DATA/predictions/image_siglip/s0/$2" >/dev/null; then
    combine="$combine neural_experts=text_bge+image_siglip+meta_rf"
    if compgen -G "$DATA/predictions/vlm_lora/s0/$2" >/dev/null; then
      combine="$combine full_v2=text_bge+image_siglip+meta_rf+vlm_lora"
    fi
  fi
  python $S/summarize_v2.py $options --combine $combine --reference cpu_text_meta
}

case "${1:-}" in
  check)
    prepare
    for m in $ALL; do python $S/train_neural_v2.py --methods "$m" --dry-run; done
    python $S/run_vlm_v2.py --mode zero_shot --dry-run
    python $S/run_vlm_v2.py --mode lora --dry-run $VLM
    echo "CHECK PASSED" ;;
  pilot)
    prepare
    python $S/run_cpu_baselines.py
    python $S/train_neural_v2.py --methods $PILOT --seeds 0
    python $S/run_vlm_v2.py --mode zero_shot
    python $S/run_vlm_v2.py --mode zero_shot --show-page
    python $S/run_vlm_v2.py --mode lora $VLM
    tables folds fold4.csv ;;
  full)
    prepare
    python $S/run_cpu_baselines.py
    python $S/train_neural_v2.py --methods $ALL --seeds 0 1 2
    python $S/train_neural_v2.py --methods $ALL --seeds 0 1 2 --splits temporal
    python $S/run_vlm_v2.py --mode zero_shot --splits fold0 fold1 fold2 fold3 fold4 temporal
    python $S/run_vlm_v2.py --mode zero_shot --show-page --splits fold0 fold1 fold2 fold3 fold4 temporal
    python $S/run_vlm_v2.py --mode lora --splits fold0 fold1 fold2 fold3 fold4 temporal $VLM
    tables folds fold4.csv
    tables temporal temporal.csv ;;
  table)
    tables folds fold4.csv
    tables temporal temporal.csv ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
