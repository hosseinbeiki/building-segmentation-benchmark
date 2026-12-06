"""SAM zero-shot evaluation on building extraction.

Approach
--------
SAM is used in "everything" mode (SamAutomaticMaskGenerator) — no prompts,
no fine-tuning. The resulting masks are filtered by heuristics that match
building-like objects, then merged into a binary building mask.

Heuristic filter (documented in README, defensible as SAM's "best zero-shot"):
  - predicted_iou >= 0.80
  - stability_score >= 0.90
  - area in [200, 50000] px  (building-like at 512x512, 0.3 m/px)
  - bbox aspect ratio in [0.2, 5.0]

This is NOT fine-tuning; it is heuristic post-processing of SAM's zero-shot
output. Reported metrics are honest lower-bound estimates of what SAM could
do with training.

Usage:
    python -m src.sam_zeroshot --n-tiles 25
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

from .config import repo_root
from .data import InriaSample, InriaTiledDataset
from .metrics import all_metrics


CHECKPOINT = "checkpoints/sam_vit_b_01ec64.pth"


def load_sam(device):
    ckpt = repo_root() / CHECKPOINT
    sam = sam_model_registry["vit_b"](checkpoint=str(ckpt))
    sam.to(device)
    sam.eval()
    return sam


def make_generator(sam):
    return SamAutomaticMaskGenerator(
        sam,
        points_per_side=32,
        pred_iou_thresh=0.80,
        stability_score_thresh=0.90,
        min_mask_region_area=100,
        output_mode="binary_mask",
    )


def masks_to_building_binary(masks, H, W):
    """Filter building-like masks and merge into binary mask."""
    binary = np.zeros((H, W), dtype=bool)
    for m in masks:
        area = int(m["area"])
        if not (200 <= area <= 50000):
            continue
        bx, by, bw, bh = m["bbox"]
        if bh == 0 or bw == 0:
            continue
        ar = bw / bh
        if not (0.2 <= ar <= 5.0):
            continue
        binary |= m["segmentation"]
    return binary.astype(np.uint8)


def load_holdout_tiled(tile_size=512, overlap=64):
    root = repo_root() / "data" / "raw" / "inria" / "test_holdout"
    imgs = sorted((root / "images").glob("*.tif"))
    gts = {p.name: p for p in (root / "gt").glob("*.tif")}
    samples = []
    for ip in imgs:
        if ip.name in gts:
            st = ip.stem
            city = "vienna" if st.startswith("vienna") else ("tyrol-w" if st.startswith("tyrol-w") else "unknown")
            samples.append(InriaSample(image_path=ip, mask_path=gts[ip.name], city=city))
    ds = InriaTiledDataset(samples, tile_size=tile_size, overlap=overlap)
    return ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-tiles", type=int, default=25, help="random sample of holdout tiles")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    print("loading SAM ViT-B...")
    sam = load_sam(device)
    gen = make_generator(sam)
    print("SAM ready.")

    ds = load_holdout_tiled(tile_size=512, overlap=64)
    print(f"holdout dataset: {len(ds)} tiles")

    rng = random.Random(args.seed)
    n = min(args.n_tiles, len(ds))
    idxs = rng.sample(range(len(ds)), n)
    print(f"sampling {n} tiles (seed={args.seed})\n")

    all_logits_list = []
    all_gt_list = []
    per_tile = []
    t0 = time.time()

    for k, idx in enumerate(idxs, 1):
        img_t, gt_t, _meta = ds[idx]  # CHW float [0,1], 1HW
        img_np = (img_t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        H, W = img_np.shape[:2]

        masks = gen.generate(img_np)
        pred = masks_to_building_binary(masks, H, W)
        gt = (gt_t[0].numpy() > 0.5).astype(np.uint8)

        # Fake logits: 10 for pred, -10 for not (to reuse all_metrics)
        logits = torch.from_numpy(pred.astype(np.float32) * 20 - 10).unsqueeze(0).unsqueeze(0)
        gt_tensor = torch.from_numpy(gt.astype(np.float32)).unsqueeze(0).unsqueeze(0)

        m = all_metrics(logits, gt_tensor, threshold=0.5)
        per_tile.append({
            "tile_idx": idx,
            "n_masks_raw": len(masks),
            "n_masks_kept": sum(
                1 for x in masks
                if 200 <= x["area"] <= 50000
                and (x["bbox"][3] > 0 and x["bbox"][2] > 0)
                and 0.2 <= (x["bbox"][2] / max(1, x["bbox"][3])) <= 5.0
            ),
            "iou": round(float(m["iou"]), 4),
            "dice": round(float(m["dice"]), 4),
            "boundary_iou": round(float(m["boundary_iou"]), 4),
            "hd95": round(float(m["hd95"]), 2),
        })
        if k % 5 == 0 or k == n:
            print(f"  [{k:3d}/{n}] tile={idx}  raw_masks={len(masks):3d}  IoU={m['iou']:.4f}  ({time.time()-t0:.1f}s)")

        all_logits_list.append(logits)
        all_gt_list.append(gt_tensor)

    # Aggregate
    ious = [t["iou"] for t in per_tile]
    dices = [t["dice"] for t in per_tile]
    biou = [t["boundary_iou"] for t in per_tile]
    hd95 = [t["hd95"] for t in per_tile]
    avg_raw = float(np.mean([t["n_masks_raw"] for t in per_tile]))
    avg_kept = float(np.mean([t["n_masks_kept"] for t in per_tile]))

    summary = {
        "model": "sam_vit_b_zeroshot",
        "checkpoint": CHECKPOINT,
        "n_tiles": n,
        "seed": args.seed,
        "metrics": {
            "iou": round(float(np.mean(ious)), 4),
            "iou_std": round(float(np.std(ious, ddof=1)), 4),
            "dice": round(float(np.mean(dices)), 4),
            "boundary_iou": round(float(np.mean(biou)), 4),
            "hd95": round(float(np.mean(hd95)), 2),
            "hd95_std": round(float(np.std(hd95, ddof=1)), 2),
        },
        "masks": {
            "avg_raw_per_tile": round(avg_raw, 1),
            "avg_kept_per_tile": round(avg_kept, 1),
        },
        "per_tile": per_tile,
        "config": {
            "points_per_side": 32,
            "pred_iou_thresh": 0.80,
            "stability_score_thresh": 0.90,
            "area_range": [200, 50000],
            "aspect_ratio_range": [0.2, 5.0],
        },
    }

    out = repo_root() / "results" / "extended" / "sam_zeroshot.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print("SAM zero-shot (holdout sample)")
    print("=" * 60)
    print(f"  tiles       : {n}")
    print(f"  IoU         : {summary['metrics']['iou']:.4f} ± {summary['metrics']['iou_std']:.4f}")
    print(f"  Dice        : {summary['metrics']['dice']:.4f}")
    print(f"  BoundaryIoU : {summary['metrics']['boundary_iou']:.4f}")
    print(f"  HD95        : {summary['metrics']['hd95']:.2f} px")
    print(f"  raw masks/tile   : {avg_raw:.1f}")
    print(f"  kept masks/tile  : {avg_kept:.1f}")
    print(f"\nWrote {out}")
    print(f"Total time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
