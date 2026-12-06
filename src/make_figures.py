"""Generate final README figures (D4 + error analysis + extended plots)."""
from __future__ import annotations

import csv
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from .config import repo_root
from .data import InriaSample, InriaTiledDataset
from .evaluate import load_checkpoint


CHECKPOINTS = {
    "U-Net":       "checkpoints/unet/best.pt",
    "U-Net++":     "checkpoints/unetpp/best.pt",
    "SegFormer":   "checkpoints/segformer/best.pt",
}


def _load_all(device):
    out = {}
    for name, p in CHECKPOINTS.items():
        out[name], _ = load_checkpoint(p, device=device)
        out[name].eval()
    return out


def _load_holdout_candidates():
    root = repo_root() / "data" / "raw" / "inria" / "test_holdout"
    imgs = sorted((root / "images").glob("*.tif"))
    gts = {p.name: p for p in (root / "gt").glob("*.tif")}
    pairs = []
    for img_p in imgs:
        if img_p.name in gts:
            stem = img_p.stem
            city = ("vienna" if stem.startswith("vienna")
                    else "tyrol-w" if stem.startswith("tyrol-w")
                    else "unknown")
            # Only keep samples with some buildings
            arr = np.array(Image.open(gts[img_p.name]))
            if arr.max() > 0:
                pairs.append(InriaSample(image_path=img_p, mask_path=gts[img_p.name], city=city))
    return pairs


def _render_comparison(sample, models, device, out_path):
    ds = InriaTiledDataset([sample], tile_size=512, overlap=0)
    if len(ds) == 0:
        return False
    img, gt, _ = ds[0]
    img_b = img.unsqueeze(0).to(device)

    n = len(models)
    fig, axes = plt.subplots(1, 2 + n, figsize=(3.2 * (2 + n), 3.8), constrained_layout=True)
    if (2 + n) == 1:
        axes = [axes]

    img_hwc = img.permute(1, 2, 0).numpy().clip(0, 1)
    axes[0].imshow(img_hwc); axes[0].set_title("Input", fontsize=10); axes[0].axis("off")
    axes[1].imshow(gt[0].numpy(), cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground truth", fontsize=10); axes[1].axis("off")

    with torch.no_grad():
        for i, (name, model) in enumerate(models.items()):
            prob = torch.sigmoid(model(img_b))[0, 0].cpu().numpy()
            pred = (prob > 0.5).astype(np.float32)
            g = gt[0].numpy()
            tp = ((pred > 0) & (g > 0.5)).sum()
            fp = ((pred > 0) & (g <= 0.5)).sum()
            fn = ((pred == 0) & (g > 0.5)).sum()
            iou = tp / max(1, tp + fp + fn)
            axes[2 + i].imshow(pred, cmap="gray", vmin=0, vmax=1)
            axes[2 + i].set_title(f"{name}\nIoU={iou:.3f}", fontsize=10)
            axes[2 + i].axis("off")

    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return True


def _make_r7_bar(out_path):
    rows = list(csv.DictReader(open("results/extended/r7_size_stratified.csv")))
    data = defaultdict(dict)
    for r in rows:
        data[r["size_bin"]][r["model"]] = float(r["iou"])
    bins = ["small(<500px2)", "medium(500-5000)", "large(>5000)"]
    models = ["unet", "unetpp", "segformer"]
    labels = {"unet": "U-Net", "unetpp": "U-Net++", "segformer": "SegFormer"}
    colors = {"unet": "#1f77b4", "unetpp": "#ff7f0e", "segformer": "#2ca02c"}
    x = np.arange(len(bins)); w = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.2), constrained_layout=True)
    for i, m in enumerate(models):
        vals = [data[b].get(m, 0) for b in bins]
        ax.bar(x + (i - 1) * w, vals, w, label=labels[m], color=colors[m])
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["Small\n(<500 px$^2$)", "Medium\n(500–5000 px$^2$)", "Large\n(>5000 px$^2$)"])
    ax.set_ylabel("IoU"); ax.set_title("Performance by building size (Kitsap val)")
    ax.legend(); ax.grid(True, alpha=0.3, axis="y"); ax.set_ylim(0, 0.8)
    fig.savefig(out_path, dpi=140, bbox_inches="tight"); plt.close(fig)


def _make_r1_bar(out_path):
    rows = list(csv.DictReader(open("results/extended/r1_per_city.csv")))
    data = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        data[r["city"]][r["role"]][r["model"]] = float(r["iou"])
    cities = ["austin", "chicago", "kitsap"]
    roles = {"austin": "in-sample", "chicago": "in-sample", "kitsap": "out-of-sample"}
    models = ["unet", "unetpp", "segformer"]
    labels = {"unet": "U-Net", "unetpp": "U-Net++", "segformer": "SegFormer"}
    colors = {"unet": "#1f77b4", "unetpp": "#ff7f0e", "segformer": "#2ca02c"}
    x = np.arange(len(cities)); w = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    for i, m in enumerate(models):
        vals = [data[c][roles[c]].get(m, 0) for c in cities]
        ax.bar(x + (i - 1) * w, vals, w, label=labels[m], color=colors[m])
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n({roles[c]})" for c in cities])
    ax.set_ylabel("IoU"); ax.set_title("Per-city performance — in-sample vs out-of-sample")
    ax.legend(); ax.grid(True, alpha=0.3, axis="y"); ax.set_ylim(0, 0.9)
    fig.savefig(out_path, dpi=140, bbox_inches="tight"); plt.close(fig)


def main():
    out = repo_root() / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[fig] Loading 3 models on {device}...")
    models = _load_all(device)

    print("[fig] Building holdout comparison figures...")
    candidates = _load_holdout_candidates()
    rng = np.random.default_rng(42)
    picks = rng.choice(len(candidates), size=min(3, len(candidates)), replace=False)
    for i, idx in enumerate(picks, 1):
        s = candidates[idx]
        path = out / f"comparison_holdout_{i:02d}.png"
        ok = _render_comparison(s, models, device, path)
        print(f"[fig]   {'OK' if ok else 'SKIP'} {path.name}  ({s.image_path.name})")

    print("[fig] Copying extended plots...")
    for src, dst_name in [
        ("results/extended/r2_threshold_sweep.png", "r2_threshold_sweep.png"),
        ("results/extended/r6_failures/segformer_top5.png", "r6_failures_segformer.png"),
    ]:
        src_p = repo_root() / src
        if src_p.exists():
            shutil.copy(src_p, out / dst_name)
            print(f"[fig]   copied {dst_name}")

    print("[fig] Generating bar charts...")
    _make_r7_bar(out / "r7_size_stratified.png")
    print("[fig]   r7_size_stratified.png")
    _make_r1_bar(out / "r1_per_city.png")
    print("[fig]   r1_per_city.png")

    print(f"\n[fig] Final figures in {out}:")
    for f in sorted(out.glob("*.png")):
        print(f"  {f.name:36s} {f.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
