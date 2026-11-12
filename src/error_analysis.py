"""Quantitative error analysis (A4).

Classifies each val tile into one of:
    well_segmented, small_object_failure, fp_dominant,
    fn_dominant, boundary_error, other
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .config import load_config, repo_root
from .data import InriaTiledDataset, list_inria_samples, spatial_split_by_city
from .evaluate import load_checkpoint


CHECKPOINTS = {
    "unet":      "checkpoints/unet/best.pt",
    "unetpp":    "checkpoints/unetpp/best.pt",
    "segformer": "checkpoints/segformer/best.pt",
}

# Thresholds
MIN_GT_AREA       = 100
SMALL_GT_AREA     = 1000
SMALL_IOU_MAX     = 0.4
WELL_IOU_MIN      = 0.7
FP_PIX_MIN        = 500
FN_PIX_MIN        = 500
FP_FN_RATIO       = 1.5
BOUNDARY_IOU_MAX  = 0.3
BOUNDARY_IOU_MIN  = 0.5


def classify(tp, fp, fn, gt_area, iou, biou):
    if gt_area < MIN_GT_AREA:
        return None  # skip (empty)
    if iou >= WELL_IOU_MIN:
        return "well_segmented"
    if gt_area < SMALL_GT_AREA and iou < SMALL_IOU_MAX:
        return "small_object_failure"
    if fp > FP_PIX_MIN and fp > FP_FN_RATIO * fn:
        return "fp_dominant"
    if fn > FN_PIX_MIN and fn > FP_FN_RATIO * fp:
        return "fn_dominant"
    if iou >= BOUNDARY_IOU_MIN and biou < BOUNDARY_IOU_MAX:
        return "boundary_error"
    return "other"


def get_val_loader(cfg):
    root = repo_root() / cfg["data"]["root"]
    all_s = list_inria_samples(root, "train", require_masks=True)
    _, samples = spatial_split_by_city(all_s, val_city=cfg["data"].get("val_city", "kitsap"))
    ds = InriaTiledDataset(samples, tile_size=int(cfg["data"]["tile_size"]),
                           overlap=int(cfg["data"]["inference_overlap"]))
    return DataLoader(ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=False), len(samples)


def boundary_from_np(mask, k=5):
    """Simple boundary extraction via max-pool dilation-erosion."""
    from scipy import ndimage as ndi
    m = mask.astype(np.float32)
    dil = ndi.maximum_filter(m, size=k)
    ero = ndi.minimum_filter(m, size=k)
    return (dil - ero) > 0.5


def analyze_model(model, loader, device):
    counts = Counter()
    per_tile_records = []

    with torch.no_grad():
        for images, masks, meta in loader:
            probs = torch.sigmoid(model(images.to(device))).cpu().numpy()
            for b in range(images.size(0)):
                p = (probs[b, 0] > 0.5)
                g = (masks[b, 0].numpy() > 0.5)

                tp = int((p & g).sum())
                fp = int((p & ~g).sum())
                fn = int((~p & g).sum())
                gt_area = int(g.sum())

                if tp + fp + fn == 0:
                    iou = 1.0
                else:
                    iou = tp / (tp + fp + fn)

                if gt_area == 0 and p.sum() == 0:
                    biou = 1.0
                elif gt_area == 0 or p.sum() == 0:
                    biou = 0.0
                else:
                    pb = boundary_from_np(p)
                    gb = boundary_from_np(g)
                    inter = (pb & gb).sum()
                    union = (pb | gb).sum()
                    biou = float(inter / max(1, union))

                category = classify(tp, fp, fn, gt_area, iou, biou)
                if category is None:
                    continue
                counts[category] += 1
                per_tile_records.append({
                    "category": category,
                    "tp": tp, "fp": fp, "fn": fn,
                    "gt_area": gt_area,
                    "iou": round(float(iou), 4),
                    "biou": round(float(biou), 4),
                })

    total = sum(counts.values())
    return counts, total, per_tile_records


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    cfg = load_config("configs/segformer.yaml")
    loader, n_imgs = get_val_loader(cfg)
    print("val tiles:", len(loader.dataset), "from", n_imgs, "images")

    out_dir = repo_root() / "results" / "extended"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for name, ckpt in CHECKPOINTS.items():
        print("[" + name + "]")
        model, _ = load_checkpoint(ckpt, device=device)
        counts, total, records = analyze_model(model, loader, device)
        print("  analyzed tiles:", total)

        for cat in ("well_segmented", "small_object_failure",
                    "fp_dominant", "fn_dominant", "boundary_error", "other"):
            n = counts.get(cat, 0)
            pct = 100 * n / max(1, total)
            print(f"    {cat:22s} {n:5d} ({pct:5.2f}%)")

        summary.append({
            "model": name,
            "n_tiles_analyzed": total,
            "counts": dict(counts),
            "percentages": {cat: round(100 * counts.get(cat, 0) / max(1, total), 2)
                           for cat in ("well_segmented", "small_object_failure",
                                       "fp_dominant", "fn_dominant",
                                       "boundary_error", "other")},
        })

    out_json = out_dir / "a4_error_taxonomy.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print()
    print("Wrote", out_json)


if __name__ == "__main__":
    main()
