#!/usr/bin/env python3
"""Cut the creatives out of the screenshots and remove image leakage from the splits.

    python projects/fb_ads_vn/scripts/prepare_images_v2.py --images <folder with <ad id>.png>

Run after prepare_data_v2.py. Writes to data/processed_v2/:
  creatives/<id>.jpg   the picture alone, at most 448 px on its long side
  images.csv           status and perceptual hash of each ad's screenshot
  splits.csv           rewritten: training ads whose picture (almost) equals one of
                       validation or test are purged, and likewise validation vs test
  image_report.json    counts, and how well the status alone predicts the label
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT.parents[1]))

from projects.fb_ads_vn.adapter.creative_crop import locate_creative
from projects.fb_ads_vn.adapter.splits_v2 import purge_by_hash
from projects.fb_ads_vn.adapter.table_v2 import build_splits, load_v2, save_splits

EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")


def dhash(image: Image.Image, size: int = 16) -> str:
    """Difference hash of size*size bits; close pictures differ in few bits."""
    small = np.asarray(image.convert("L").resize((size + 1, size), Image.LANCZOS), dtype=int)
    return np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex()


def process(job) -> dict:
    ad_id, source, target, max_side = job
    if source is None:
        return {"id": ad_id, "status": "no_file", "hash": ""}
    try:
        with Image.open(source) as opened:
            image = opened.convert("RGB")
    except OSError:
        return {"id": ad_id, "status": "unreadable", "hash": ""}
    status, box = locate_creative(image)
    if box is None:
        return {"id": ad_id, "status": status, "hash": ""}
    creative = image.crop(box)
    code = dhash(creative)
    creative.thumbnail((max_side, max_side))
    creative.save(target, quality=92)
    return {"id": ad_id, "status": status, "hash": code}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", default=str(PROJECT_ROOT / "data/raw/ad_images"))
    parser.add_argument("--data", default=str(PROJECT_ROOT / "data/processed_v2"))
    parser.add_argument("--max-side", type=int, default=448)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0, help="Seed of the page folds, as in prepare_data_v2.py")
    args = parser.parse_args()

    data = Path(args.data)
    df = load_v2(data)
    creatives = data / "creatives"
    creatives.mkdir(exist_ok=True)
    found = {p.stem: p for p in Path(args.images).rglob("*") if p.suffix.lower() in EXTENSIONS}
    jobs = [(i, found.get(i), creatives / f"{i}.jpg", args.max_side) for i in df["id"]]
    with ProcessPoolExecutor(args.workers) as pool:
        images = pd.DataFrame(pool.map(process, jobs, chunksize=32))
    images["image_usable"] = images["status"].isin(["ok", "fallback"])
    images.to_csv(data / "images.csv", index=False)

    # Text layouts ("fallback") are hashed too, but white cards look alike: match only real pictures.
    hashes = images["hash"].where(images["status"] == "ok", "")
    splits = build_splits(df, args.seed)  # from scratch, so that running twice changes nothing
    report = {"status": images["status"].value_counts().to_dict(), "purged_by_picture": {}}
    for name in splits.columns.drop("id"):
        before = splits[name].copy()
        splits[name] = purge_by_hash(splits[name], hashes)
        report["purged_by_picture"][name] = {
            part: int(((before == part) & (splits[name] == "purged")).sum()) for part in ("train", "val")}
    save_splits(splits, data)

    report["positive_rate_by_status"] = df["label"].groupby(images["status"]).mean().round(3).to_dict()
    if images["image_usable"].nunique() == 2:
        report["auc_of_having_a_picture"] = round(roc_auc_score(df["label"], images["image_usable"]), 3)
    (data / "image_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if images["image_usable"].mean() < 0.5:
        print("WARNING: fewer than half of the ads have a usable picture. Is --images the full folder?")


if __name__ == "__main__":
    main()
