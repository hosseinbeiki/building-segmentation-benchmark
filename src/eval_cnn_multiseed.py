"""Evaluate all 4 new CNN seed checkpoints (A1-A4)."""
import json
from pathlib import Path

import torch
from src.config import repo_root
from src.data import InriaSample, InriaTiledDataset, list_inria_samples, spatial_split_by_city
from src.evaluate import load_checkpoint, evaluate_checkpoint
from torch.utils.data import DataLoader


CHECKPOINTS = [
    ("unet_seed123",    "checkpoints/unet_seed123/best.pt"),
    ("unet_seed2024",   "checkpoints/unet_seed2024/best.pt"),
    ("unetpp_seed123",  "checkpoints/unetpp_seed123/best.pt"),
    ("unetpp_seed2024", "checkpoints/unetpp_seed2024/best.pt"),
]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = repo_root() / "data" / "raw" / "inria"
    all_s = list_inria_samples(root, "train", require_masks=True)
    _, val_s = spatial_split_by_city(all_s, val_city="kitsap")
    val_loader = DataLoader(
        InriaTiledDataset(val_s, tile_size=512, overlap=64),
        batch_size=4, shuffle=False, num_workers=0, pin_memory=False,
    )

    ho = root / "test_holdout"
    ho_imgs = sorted((ho / "images").glob("*.tif"))
    ho_gts = {p.name: p for p in (ho / "gt").glob("*.tif")}
    ho_samples = []
    for ip in ho_imgs:
        if ip.name in ho_gts:
            st = ip.stem
            city = "vienna" if st.startswith("vienna") else ("tyrol-w" if st.startswith("tyrol-w") else "unknown")
            ho_samples.append(InriaSample(image_path=ip, mask_path=ho_gts[ip.name], city=city))
    ho_loader = DataLoader(
        InriaTiledDataset(ho_samples, tile_size=512, overlap=64),
        batch_size=4, shuffle=False, num_workers=0, pin_memory=False,
    )

    results = []
    for name, ckpt in CHECKPOINTS:
        ckpt_p = repo_root() / ckpt
        if not ckpt_p.exists():
            print(f"  SKIP {name}: not found")
            continue
        print(f"\n[{name}]")
        model, _ = load_checkpoint(ckpt, device=device)
        m_val = evaluate_checkpoint(model, val_loader, device, split="val")
        m_ho = evaluate_checkpoint(model, ho_loader, device, split="test_holdout")
        print(f"  val={m_val['iou']:.4f}  ho={m_ho['iou']:.4f}")
        results.append({
            "model": name,
            "val": {k: round(float(m_val[k]), 4) for k in ("iou", "dice", "boundary_iou", "precision", "recall")},
            "val_hd95": round(float(m_val["hd95"]), 2),
            "holdout": {k: round(float(m_ho[k]), 4) for k in ("iou", "dice", "boundary_iou", "precision", "recall")},
            "holdout_hd95": round(float(m_ho["hd95"]), 2),
        })

    out = repo_root() / "results" / "extended" / "cnn_multiseed_eval.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {out}  ({len(results)}/{len(CHECKPOINTS)} evaluated)")


if __name__ == "__main__":
    main()
