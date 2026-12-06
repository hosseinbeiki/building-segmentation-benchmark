"""Prepare the cross-city holdout split (Vienna + Tyrol-W).

The official Inria `train/` folder contains 180 tiles from 5 cities:
austin, chicago, kitsap, tyrol-w, vienna. This benchmark reserves
`tyrol-w` and `vienna` as a *cross-city holdout* that the models never
see during training or validation.

This script:

  1. Reads the source `data/raw/inria/train/{images,gt}/` folder.
  2. Copies (not moves) every file whose stem begins with `vienna`
     or `tyrol-w` into `data/raw/inria/test_holdout/{images,gt}/`.
  3. Prints a summary: how many files copied, how many skipped.

The original `train/` folder is left unchanged. This is safe: the split is
enforced in code (`TRAIN_CITIES` / `HOLDOUT_CITIES` in `src/data.py`, plus
`train_cities` / `holdout_cities` in every config), so Vienna and Tyrol-W are
excluded from training, pre-tiling and validation even while their files still
sit in `train/`. Run this script ONCE before holdout evaluation.

Usage:

    python scripts/prepare_holdout.py
    python scripts/prepare_holdout.py --source data/raw/inria --dest data/raw/inria/test_holdout
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

try:  # single source of truth: src/data.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.data import HOLDOUT_CITIES  # noqa: E402
except Exception:  # torch may be missing when only preparing files
    HOLDOUT_CITIES = ("vienna", "tyrol-w")


def _is_holdout_file(stem: str) -> bool:
    return any(stem.startswith(c) for c in HOLDOUT_CITIES)


def prepare(source: Path, dest: Path, dry_run: bool = False) -> int:
    train_images = source / "train" / "images"
    train_gt = source / "train" / "gt"

    if not train_images.exists():
        print(f"ERROR: source images dir not found: {train_images}", file=sys.stderr)
        return 1
    if not train_gt.exists():
        print(f"ERROR: source gt dir not found: {train_gt}", file=sys.stderr)
        return 1

    dest_images = dest / "images"
    dest_gt = dest / "gt"

    images = [p for p in sorted(train_images.iterdir()) if p.suffix.lower() in (".tif", ".tiff", ".png")]
    candidates = [p for p in images if _is_holdout_file(p.stem)]

    if not candidates:
        # Two explanations possible:
        # (a) Inria train/ not populated -> real error
        # (b) holdout was already moved in a previous run -> already prepared
        existing_holdout = (
            len(list(dest_images.glob("*.tif"))) if dest_images.exists() else 0
        )
        if existing_holdout >= 60:  # threshold: at least 60 of 72 possible
            print(f"Already prepared: {dest} contains {existing_holdout} images.")
            print(f"  Source folder {train_images} has no Vienna+Tyrol-W tiles (already moved).")
            print("  Nothing to do: the holdout folder is populated.")
            return 0
        print(f"WARNING: no files matching {HOLDOUT_CITIES} found in {train_images}", file=sys.stderr)
        print("   Neither train/ has the holdout tiles nor is test_holdout/ populated.", file=sys.stderr)
        print("   Please download Inria (train/{images,gt}) first.", file=sys.stderr)
        return 1

    n_copied = 0
    n_skipped = 0
    for img_path in candidates:
        gt_path = train_gt / img_path.name
        if not gt_path.exists():
            print(f"  SKIP (no GT): {img_path.name}")
            n_skipped += 1
            continue
        dst_img = dest_images / img_path.name
        dst_gt = dest_gt / gt_path.name
        if dst_img.exists() and dst_gt.exists():
            n_skipped += 1
            continue
        if dry_run:
            print(f"  would copy {img_path.name}")
        else:
            dest_images.mkdir(parents=True, exist_ok=True)
            dest_gt.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img_path, dst_img)
            shutil.copy2(gt_path, dst_gt)
        n_copied += 1

    print()
    print("=" * 60)
    print(f"Holdout prepared at: {dest}")
    print(f"  Copied:  {n_copied} image+gt pairs")
    print(f"  Skipped: {n_skipped}")
    if not dry_run:
        n_img = len(list(dest_images.glob("*.tif")))
        n_g = len(list(dest_gt.glob("*.tif")))
        print(f"  Final: {n_img} images, {n_g} gt files")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw/inria"))
    parser.add_argument("--dest", type=Path, default=Path("data/raw/inria/test_holdout"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    return prepare(args.source, args.dest, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
