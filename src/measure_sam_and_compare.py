"""Measure SAM stats + compare SegFormer on the SAME 100 tiles SAM used.

Outputs:
  - adds SAM entry to results/compute.json (params, size, encoder peak mem)
  - writes results/extended/segformer_on_sam_100_tiles.json
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
from segment_anything import sam_model_registry

from src.config import repo_root
from src.data import InriaSample, InriaTiledDataset
from src.evaluate import load_checkpoint
from src.metrics import all_metrics


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    # ============================================================
    # Part 1: Measure SAM stats
    # ============================================================
    print("\n[1/2] Measuring SAM ViT-B stats")
    ckpt = repo_root() / "checkpoints/sam_vit_b_01ec64.pth"
    if not ckpt.exists():
        raise FileNotFoundError(f"SAM checkpoint not found: {ckpt}")

    sam = sam_model_registry["vit_b"](checkpoint=str(ckpt))
    sam = sam.to(device).eval()

    n_params = sum(p.numel() for p in sam.parameters())
    size_mb = n_params * 4 / (1024 * 1024)
    print(f"  params: {n_params/1e6:.2f} M")
    print(f"  size (fp32): {size_mb:.2f} MB")

    # Peak memory through the image encoder (the bulk of SAM's memory)
    dummy = torch.randn(1, 3, 1024, 1024, device=device)  # SAM encoder expects 1024x1024
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = sam.image_encoder(dummy)
    torch.cuda.synchronize()
    enc_peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
    print(f"  encoder peak memory (1024x1024): {enc_peak_mb:.1f} MB")

    # Also measure decoder+prompt memory? Skip — full AMG has huge variance.

    # Update compute.json
    cj = repo_root() / "results" / "compute.json"
    data = json.loads(cj.read_text(encoding="utf-8"))
    # Remove any previous sam_vit_b entry
    data = [d for d in data if d.get("model") != "sam_vit_b"]
    data.append({
        "model": "sam_vit_b",
        "params_m": round(n_params / 1e6, 2),
        "size_mb": round(size_mb, 2),
        "flops": None,
        "flops_g": None,
        "peak_mem_mb": round(enc_peak_mb, 1),
        "note": (
            "FLOPs not measured (fvcore cannot trace SAM's attention ops). "
            "Peak memory measured on the image encoder only (512x512); "
            "full AMG peak is higher and configuration-dependent."
        ),
    })
    cj.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"  Updated {cj}")

    # Free SAM
    del sam
    torch.cuda.empty_cache()

    # ============================================================
    # Part 2: SegFormer on the SAME 100 tiles
    # ============================================================
    print("\n[2/2] SegFormer on the SAME 100 tiles SAM used")

    # Rebuild the exact same holdout dataset used by sam_zeroshot.py
    root_ho = repo_root() / "data" / "raw" / "inria" / "test_holdout"
    imgs = sorted((root_ho / "images").glob("*.tif"))
    gts = {p.name: p for p in (root_ho / "gt").glob("*.tif")}
    samples = []
    for ip in imgs:
        if ip.name in gts:
            st = ip.stem
            city = "vienna" if st.startswith("vienna") else (
                "tyrol-w" if st.startswith("tyrol-w") else "unknown"
            )
            samples.append(InriaSample(image_path=ip, mask_path=gts[ip.name], city=city))
    ds = InriaTiledDataset(samples, tile_size=512, overlap=64)
    print(f"  holdout dataset: {len(ds)} tiles, {len(samples)} images")

    # Same sampling as sam_zeroshot.py: random.Random(seed=42).sample(range(len(ds)), 100)
    rng = random.Random(42)
    idxs = rng.sample(range(len(ds)), 100)

    # Verify against SAM's saved per_tile to confirm same tiles
    sam_json = json.loads(
        (repo_root() / "results/extended/sam_zeroshot.json").read_text(encoding="utf-8")
    )
    sam_tile_idxs = [t["tile_idx"] for t in sam_json["per_tile"]]
    if sam_tile_idxs == idxs:
        print(f"  tile IDs match SAM's saved sample exactly ✓")
    else:
        print(f"  WARNING: tile IDs differ from SAM's saved sample!")
        print(f"    our first 5: {idxs[:5]}")
        print(f"    SAM first 5: {sam_tile_idxs[:5]}")

    # Load SegFormer
    seg, _ = load_checkpoint("checkpoints/segformer/best.pt", device=device)
    seg.eval()

    ious = []
    with torch.no_grad():
        for k, idx in enumerate(idxs, 1):
            img, gt, _ = ds[idx]
            logits = seg(img.unsqueeze(0).to(device))
            gt_t = gt.unsqueeze(0)  # 1, 1, H, W
            m = all_metrics(logits.cpu(), gt_t)
            ious.append(float(m["iou"]))
            if k % 20 == 0:
                print(f"  [{k:3d}/100] running mean IoU = {np.mean(ious):.4f}")

    ious = np.array(ious)
    print(f"\n  SegFormer on same 100 tiles: IoU = {ious.mean():.4f} ± {ious.std(ddof=1):.4f}")

    out = {
        "model": "segformer_on_sam_100_tiles",
        "checkpoint": "checkpoints/segformer/best.pt",
        "n_tiles": 100,
        "seed": 42,
        "tile_indices": idxs,
        "iou_mean": round(float(ious.mean()), 4),
        "iou_std": round(float(ious.std(ddof=1)), 4),
    }
    out_path = repo_root() / "results/extended/segformer_on_sam_100_tiles.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"  Saved: {out_path}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY: SAM vs SegFormer on the SAME 100 holdout tiles")
    print("=" * 60)
    print(f"  SAM ViT-B (zero-shot)  : {sam_json['metrics']['iou']:.4f} ± {sam_json['metrics']['iou_std']:.4f}")
    print(f"  SegFormer-B2 (trained) : {ious.mean():.4f} ± {ious.std(ddof=1):.4f}")
    print(f"  Gap (SegFormer - SAM)  : {ious.mean() - sam_json['metrics']['iou']:+.4f}")


if __name__ == "__main__":
    main()


