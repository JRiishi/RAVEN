"""
COCO 2017 Negative Data Mining Script for RAVEN
----------------------------------------------
Identifies all images in COCO 2017 (train2017 and val2017) that do NOT contain
any 'person' (category_id == 1) annotations, optionally filters out images whose
captions suggest unannotated humans, and copies the clean negative images +
empty YOLO .txt labels into the RAVEN dataset directory.

Usage:
    python scripts/mine_coco_negatives.py --coco-dir D:\\coco2017 --target-dir data
"""

import argparse
import json
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tqdm import tqdm

HUMAN_CAPTION_PATTERN = re.compile(
    r"\b(person|people|man|men|woman|women|boy|boys|girl|girls|child|children|"
    r"kid|kids|lady|guy|someone|player|rider|skier|surfer|worker|pedestrian|crowd)\b",
    re.IGNORECASE,
)


def find_coco_json(coco_dir: Path, filename: str) -> Path:
    for candidate in [coco_dir / "annotations" / filename, coco_dir / filename]:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find {filename} in {coco_dir}")


def get_clean_negative_filenames(coco_dir: Path, coco_split: str, filter_captions: bool = True):
    inst_path = find_coco_json(coco_dir, f"instances_{coco_split}.json")
    print(f"Parsing {inst_path}...")
    with open(inst_path, "r", encoding="utf-8") as f:
        inst = json.load(f)

    person_cat_ids = {c["id"] for c in inst["categories"] if c["name"] == "person"}
    all_images = {img["id"]: img["file_name"] for img in inst["images"]}
    person_img_ids = {
        ann["image_id"] for ann in inst["annotations"] if ann["category_id"] in person_cat_ids
    }
    neg_ids = set(all_images.keys()) - person_img_ids

    flagged_ids = set()
    if filter_captions:
        cap_path = find_coco_json(coco_dir, f"captions_{coco_split}.json")
        print(f"Filtering caption noise using {cap_path}...")
        with open(cap_path, "r", encoding="utf-8") as f:
            cap = json.load(f)
        for ann in cap["annotations"]:
            iid = ann["image_id"]
            if iid in neg_ids and HUMAN_CAPTION_PATTERN.search(ann["caption"]):
                flagged_ids.add(iid)

    clean_ids = sorted(neg_ids - flagged_ids)
    filenames = [all_images[iid] for iid in clean_ids]
    return {
        "total": len(all_images),
        "positive": len(person_img_ids),
        "raw_negative": len(neg_ids),
        "caption_filtered": len(flagged_ids),
        "clean_negative": len(filenames),
        "filenames": filenames,
    }


def copy_negative_pair(task):
    src_img, dst_img, dst_lbl = task
    copied = False
    if not dst_img.exists():
        shutil.copyfile(src_img, dst_img)
        copied = True
    if not dst_lbl.exists():
        dst_lbl.touch()
    return copied


def mine_split(coco_dir: Path, target_dir: Path, coco_split: str, target_split: str, filter_captions: bool, workers: int):
    stats = get_clean_negative_filenames(coco_dir, coco_split, filter_captions=filter_captions)
    src_img_dir = coco_dir / coco_split
    dst_img_dir = target_dir / "images" / target_split
    dst_lbl_dir = target_dir / "labels" / target_split
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for fname in stats["filenames"]:
        src_img = src_img_dir / fname
        if src_img.exists():
            dst_img = dst_img_dir / fname
            dst_lbl = dst_lbl_dir / f"{Path(fname).stem}.txt"
            tasks.append((src_img, dst_img, dst_lbl))

    print(
        f"\n[{target_split.upper()}] Total COCO: {stats['total']:,} | Person: {stats['positive']:,} | "
        f"Raw Neg: {stats['raw_negative']:,} | Filtered Noise: {stats['caption_filtered']:,} | "
        f"Mining Clean Negatives: {len(tasks):,}"
    )

    copied_count = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for was_copied in tqdm(
            pool.map(copy_negative_pair, tasks, chunksize=64),
            total=len(tasks),
            desc=f"Copying {target_split} negatives",
        ):
            if was_copied:
                copied_count += 1

    # Remove stale label caches so training/eval re-indexes all images
    for cache_name in [f"{target_split}_labels_cache.pt", f"{target_split}.cache"]:
        cache_path = target_dir / "labels" / cache_name
        if cache_path.exists():
            cache_path.unlink()
            print(f"  [Cache Cleared] Removed stale {cache_path}")

    print(f"  Done [{target_split}]: {copied_count:,} new negative images copied ({len(tasks):,} total negatives ready).")


def main():
    parser = argparse.ArgumentParser(description="Mine non-person negative samples from COCO 2017")
    parser.add_argument("--coco-dir", type=str, default=r"D:\coco2017", help="Path to COCO 2017 root directory")
    parser.add_argument("--target-dir", type=str, default="data", help="Target RAVEN data directory")
    parser.add_argument("--no-caption-filter", action="store_true", help="Include caption-flagged negatives too")
    parser.add_argument("--workers", type=int, default=8, help="Parallel copy threads")
    args = parser.parse_args()

    coco_dir = Path(args.coco_dir)
    target_dir = Path(args.target_dir)
    filter_captions = not args.no_caption_filter

    mine_split(coco_dir, target_dir, "train2017", "train", filter_captions, args.workers)
    mine_split(coco_dir, target_dir, "val2017", "val", filter_captions, args.workers)


if __name__ == "__main__":
    main()
