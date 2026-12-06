"""Pre-tile Inria training images to 512x512 for fast training.

Saves tiles as PNG (image + mask pair) under::

    data/processed/inria/train/images/{stem}_{y:04d}_{x:04d}.png
    data/processed/inria/train/gt/{stem}_{y:04d}_{x:04d}.png

Also saves a manifest JSON with city names for potential per-city eval.
"""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import load_config, repo_root
from src.data import (
    HOLDOUT_CITIES,
    TRAIN_CITIES,
    list_inria_samples,
    sliding_window_tiles,
    spatial_split_by_city,
    load_image,
    load_mask,
)


def pre_tile_split(samples, out_root: Path, tile_size: int = 512, overlap: int = 0):
    img_dir = out_root / "images"
    gt_dir = out_root / "gt"
    img_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    manifest = {}
    for i, s in enumerate(samples):
        print(f"  [{i+1:3d}/{len(samples)}] {s.image_path.name}")
        img = load_image(s.image_path)
        mask = load_mask(s.mask_path)
        h, w = img.shape[:2]
        positions = sliding_window_tiles(h, w, tile_size, overlap)
        stem = s.image_path.stem
        for (y, x) in positions:
            tile = img[y:y + tile_size, x:x + tile_size]
            m = mask[y:y + tile_size, x:x + tile_size]
            name = f"{stem}_{y:04d}_{x:04d}"
            Image.fromarray(tile).save(img_dir / f"{name}.png", optimize=False)
            Image.fromarray((m * 255).astype(np.uint8)).save(gt_dir / f"{name}.png")
            manifest[name] = {"source": s.image_path.name, "city": s.city, "y": y, "x": x}
        print(f"           -> {len(positions)} tiles")

    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return len(manifest)


def main():
    cfg = load_config("configs/unet.yaml")
    raw_root = repo_root() / cfg["data"]["root"]
    out_base = repo_root() / "data" / "processed" / "inria"

    train = list_inria_samples(raw_root, "train", require_masks=True)
    data_cfg = cfg["data"]
    tr, _va = spatial_split_by_city(
        train,
        val_city=data_cfg.get("val_city", "kitsap"),
        train_cities=tuple(data_cfg.get("train_cities", TRAIN_CITIES)),
        holdout_cities=tuple(data_cfg.get("holdout_cities", HOLDOUT_CITIES)),
    )
    print(f"Pre-tiling {len(tr)} TRAIN images (val kept as sliding-window):")

    n = pre_tile_split(tr, out_base / "train", tile_size=512, overlap=0)
    print(f"\nTotal tiles: {n}")
    print(f"Output: {out_base / 'train'}")


if __name__ == "__main__":
    main()
