"""Extended research-grade evaluation (R1-R7).

R1. Per-city IoU breakdown (in-sample vs out-of-sample)
R2. Threshold sweep + PR curve
R3. Bootstrap 95% CI + pairwise significance
R4. Test-time augmentation (3-way: identity + hflip + vflip)
R5. Ensemble (mean of 3 models' sigmoid probabilities)
R6. Failure-mode taxonomy (worst tiles per model)
R7. Size-stratified IoU (small/medium/large buildings)

Usage:
    python -m src.extended_eval --split val --city-sample 5
    python -m src.extended_eval --split val --fast      # skip R1,R4,R5
    python -m src.extended_eval --only r2,r3            # specific only
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

from .config import load_config, repo_root
from .data import InriaSample, InriaTiledDataset, list_inria_samples, spatial_split_by_city
from .evaluate import evaluate_checkpoint, load_checkpoint


CHECKPOINTS = {
    "unet": "checkpoints/unet/best.pt",
    "unetpp": "checkpoints/unetpp/best.pt",
    "segformer": "checkpoints/segformer/best.pt",
}
CONFIGS = {
    "unet": "configs/unet.yaml",
    "unetpp": "configs/unetpp.yaml",
    "segformer": "configs/segformer.yaml",
}
OUT = Path("results/extended")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_out():
    OUT.mkdir(parents=True, exist_ok=True)


def _load_models(device):
    out = {}
    for name, p in CHECKPOINTS.items():
        if Path(p).exists():
            m, _ = load_checkpoint(p, device=device)
            m.eval()
            out[name] = m
        else:
            print(f"[load] skip {name}: {p} not found")
    return out


def _val_loader(cfg, samples=None, split="val"):
    """Build a DataLoader for val (Kitsap) or holdout (Vienna+Tyrol-W).

    split="val"     -> spatial split from train/, val_city=Kitsap
    split="holdout" -> test_holdout/ (Vienna + Tyrol-W, never seen)
    """
    from torch.utils.data import DataLoader
    if split == "holdout":
        data_root = Path(cfg["data"]["root"])
        if not data_root.is_absolute():
            data_root = repo_root() / data_root
        root_ho = data_root / "test_holdout"
        imgs = sorted((root_ho / "images").glob("*.tif"))
        gts = {p.name: p for p in (root_ho / "gt").glob("*.tif")}
        samples = []
        for ip in imgs:
            if ip.name in gts:
                st = ip.stem
                city = "vienna" if st.startswith("vienna") else (
                    "tyrol-w" if st.startswith("tyrol-w") else "unknown"
                )
                samples.append(InriaSample(
                    image_path=ip, mask_path=gts[ip.name], city=city
                ))
    else:
        root = repo_root() / cfg["data"]["root"]
        if samples is None:
            all_s = list_inria_samples(root, "train", require_masks=True)
            _, samples = spatial_split_by_city(
                all_s, val_city=cfg["data"].get("val_city", "kitsap")
            )
    ds = InriaTiledDataset(
        samples,
        tile_size=int(cfg["data"]["tile_size"]),
        overlap=int(cfg["data"]["inference_overlap"]),
    )
    return DataLoader(ds, batch_size=4, shuffle=False, num_workers=0, pin_memory=False), samples


# ---------------------------------------------------------------------------
# R1 — Per-city
# ---------------------------------------------------------------------------

def r1_per_city(models, cfg, device, n_per_city=5):
    _ensure_out()
    root = repo_root() / cfg["data"]["root"]
    train = list_inria_samples(root, "train", require_masks=True)
    kitsap = [s for s in train if s.city == "kitsap"]
    austin = [s for s in train if s.city == "austin"]
    chicago = [s for s in train if s.city == "chicago"]

    rng = random.Random(42)
    austin_sub = rng.sample(austin, min(n_per_city, len(austin)))
    chicago_sub = rng.sample(chicago, min(n_per_city, len(chicago)))

    rows = []
    for city, samples, role in [
        ("kitsap", kitsap, "out-of-sample"),
        ("austin", austin_sub, "in-sample"),
        ("chicago", chicago_sub, "in-sample"),
    ]:
        if not samples:
            continue
        print(f"[R1] {city} ({role}, {len(samples)} imgs)")
        loader, _ = _val_loader(cfg, samples)
        for name, model in models.items():
            m = evaluate_checkpoint(model, loader, device, split=city)
            rows.append({
                "model": name, "city": city, "role": role,
                "n_images": len(samples), "n_tiles": m["n_tiles"],
                "iou": round(m["iou"], 6), "dice": round(m["dice"], 6),
                "boundary_iou": round(m["boundary_iou"], 6),
                "precision": round(m["precision"], 6),
                "recall": round(m["recall"], 6),
            })
            print(f"       {name:10s} IoU={m['iou']:.4f}")

    out = OUT / "r1_per_city.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f"[R1] -> {out}")


# ---------------------------------------------------------------------------
# R2 — Threshold sweep
# ---------------------------------------------------------------------------

def r2_threshold_sweep(models, cfg, device, split="val", n_bins=256):
    _ensure_out()
    loader, _ = _val_loader(cfg, split=split)
    thresholds = np.arange(0.05, 1.00, 0.05)
    rows = []
    for name, model in models.items():
        print(f"[R2] {name}")
        hist_pos = np.zeros(n_bins, dtype=np.int64)
        hist_neg = np.zeros(n_bins, dtype=np.int64)
        with torch.no_grad():
            for images, masks, _ in loader:
                prob = torch.sigmoid(model(images.to(device))).cpu()
                p_bin = (prob * (n_bins - 1)).round().long().flatten()
                g = masks.flatten().bool()
                hist_pos += torch.bincount(p_bin[g], minlength=n_bins).numpy()
                hist_neg += torch.bincount(p_bin[~g], minlength=n_bins).numpy()
        for t in thresholds:
            idx = int(t * (n_bins - 1))
            tp = int(hist_pos[idx + 1:].sum())
            fp = int(hist_neg[idx + 1:].sum())
            fn = int(hist_pos[:idx + 1].sum())
            iou = tp / max(1, tp + fp + fn)
            dice = 2 * tp / max(1, 2 * tp + fp + fn)
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            rows.append({
                "model": name, "threshold": round(float(t), 2),
                "iou": round(float(iou), 6), "dice": round(float(dice), 6),
                "precision": round(float(prec), 6),
                "recall": round(float(rec), 6),
            })

    out = OUT / "r2_threshold_sweep.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f"[R2] -> {out}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
        for name in models:
            rs = [r for r in rows if r["model"] == name]
            ts = [r["threshold"] for r in rs]
            axes[0].plot(ts, [r["iou"] for r in rs], label=name)
            axes[1].plot(ts, [r["precision"] for r in rs], label=name)
            axes[2].plot(ts, [r["recall"] for r in rs], label=name)
        axes[0].set_title("IoU vs threshold"); axes[1].set_title("Precision vs threshold")
        axes[2].set_title("Recall vs threshold")
        for ax in axes:
            ax.set_xlabel("threshold"); ax.grid(True, alpha=0.3); ax.legend()
        fig.savefig(OUT / "r2_threshold_sweep.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"[R2] -> {OUT / 'r2_threshold_sweep.png'}")
    except Exception as e:
        print(f"[R2] plot failed: {e}")


# ---------------------------------------------------------------------------
# R3 — Bootstrap CI + pairwise significance
# ---------------------------------------------------------------------------

def r3_bootstrap_ci(models, cfg, device, split="val", n_boot=1000):
    _ensure_out()
    loader, samples = _val_loader(cfg, split=split)
    n_img = len(samples)
    rng = np.random.default_rng(42)
    results = {}

    per_image_iou = {}
    per_image_prec = {}
    per_image_rec = {}

    for name, model in models.items():
        print(f"[R3] {name}")
        tp = np.zeros(n_img, dtype=np.int64)
        fp = np.zeros(n_img, dtype=np.int64)
        fn = np.zeros(n_img, dtype=np.int64)
        with torch.no_grad():
            for images, masks, meta in loader:
                # Move predictions to CPU (masks stay on CPU from DataLoader)
                pred = (torch.sigmoid(model(images.to(device))) > 0.5).cpu()
                gt = (masks > 0.5).cpu()
                tp_b = (pred & gt).sum(dim=(1, 2, 3)).numpy()
                fp_b = (pred & ~gt).sum(dim=(1, 2, 3)).numpy()
                fn_b = (~pred & gt).sum(dim=(1, 2, 3)).numpy()
                for b in range(images.size(0)):
                    i = int(meta[b][0].item())
                    tp[i] += tp_b[b]; fp[i] += fp_b[b]; fn[i] += fn_b[b]
        iou_pi = tp / np.maximum(1, tp + fp + fn)
        prec_pi = tp / np.maximum(1, tp + fp)
        rec_pi = tp / np.maximum(1, tp + fn)

        def boot(arr):
            idxs = rng.integers(0, n_img, (n_boot, n_img))
            return arr[idxs].mean(axis=1)

        results[name] = {
            "iou": {
                "mean": float(iou_pi.mean()),
                "ci_low": float(np.percentile(boot(iou_pi), 2.5)),
                "ci_high": float(np.percentile(boot(iou_pi), 97.5)),
            },
            "precision": {
                "mean": float(prec_pi.mean()),
                "ci_low": float(np.percentile(boot(prec_pi), 2.5)),
                "ci_high": float(np.percentile(boot(prec_pi), 97.5)),
            },
            "recall": {
                "mean": float(rec_pi.mean()),
                "ci_low": float(np.percentile(boot(rec_pi), 2.5)),
                "ci_high": float(np.percentile(boot(rec_pi), 97.5)),
            },
        }
        per_image_iou[name] = iou_pi
        per_image_prec[name] = prec_pi
        per_image_rec[name] = rec_pi

    # Pairwise significance: paired bootstrap (same indices for both models)
    if "segformer" in per_image_iou:
        pairwise = {}
        a = per_image_iou["segformer"]
        for other, b in per_image_iou.items():
            if other == "segformer":
                continue
            # Paired resampling: same index array for both models per iteration
            diffs = np.empty(n_boot, dtype=np.float64)
            for k in range(n_boot):
                idx = rng.integers(0, n_img, n_img)
                diffs[k] = a[idx].mean() - b[idx].mean()
            ci_low = float(np.percentile(diffs, 2.5))
            ci_high = float(np.percentile(diffs, 97.5))
            pairwise[f"segformer_vs_{other}"] = {
                "mean_diff": float(diffs.mean()),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "significant": bool(ci_low > 0 or ci_high < 0),
                "n_boot": n_boot,
                "resampling": "paired",
            }
        results["_pairwise"] = pairwise

    out = OUT / "r3_bootstrap_ci.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[R3] -> {out}")


# ---------------------------------------------------------------------------
# R4 — Test-time augmentation (3-way)
# ---------------------------------------------------------------------------

def r4_tta(models, cfg, device, split="val"):
    _ensure_out()
    loader, samples = _val_loader(cfg, split=split)
    n_img = len(samples)
    rows = []

    for name, model in models.items():
        print(f"[R4] {name} — running identity + 3-way TTA")

        # Identity (per-image aggregation, same as TTA below for fair comparison)
        tp_id = np.zeros(n_img, dtype=np.int64)
        fp_id = np.zeros(n_img, dtype=np.int64)
        fn_id = np.zeros(n_img, dtype=np.int64)
        with torch.no_grad():
            for images, masks, meta in loader:
                pred = (torch.sigmoid(model(images.to(device))) > 0.5).cpu()
                gt = (masks > 0.5).cpu()
                tp_b = (pred & gt).sum(dim=(1, 2, 3)).numpy()
                fp_b = (pred & ~gt).sum(dim=(1, 2, 3)).numpy()
                fn_b = (~pred & gt).sum(dim=(1, 2, 3)).numpy()
                for b in range(images.size(0)):
                    i = int(meta[b][0].item())
                    tp_id[i] += tp_b[b]; fp_id[i] += fp_b[b]; fn_id[i] += fn_b[b]
        iou_id_pi = tp_id / np.maximum(1, tp_id + fp_id + fn_id)
        dice_id_pi = 2 * tp_id / np.maximum(1, 2 * tp_id + fp_id + fn_id)
        m_iou = float(iou_id_pi.mean())
        m_dice = float(dice_id_pi.mean())
        rows.append({
            "model": name, "mode": "identity",
            "iou": round(m_iou, 6), "dice": round(m_dice, 6),
            "boundary_iou": float("nan"),
            "metric": "per_image_aggregated",
        })
        print(f"       identity  IoU={m_iou:.4f}  (per-image)")

        # 3-way TTA
        tp = np.zeros(n_img, dtype=np.int64)
        fp = np.zeros(n_img, dtype=np.int64)
        fn = np.zeros(n_img, dtype=np.int64)
        with torch.no_grad():
            for images, masks, meta in loader:
                images = images.to(device)
                p_id = torch.sigmoid(model(images))
                p_h = torch.flip(torch.sigmoid(model(torch.flip(images, dims=[3]))), dims=[3])
                p_v = torch.flip(torch.sigmoid(model(torch.flip(images, dims=[2]))), dims=[2])
                p = (p_id + p_h + p_v) / 3.0
                pred = (p > 0.5).cpu()
                gt = (masks > 0.5).cpu()
                tp_b = (pred & gt).sum(dim=(1, 2, 3)).numpy()
                fp_b = (pred & ~gt).sum(dim=(1, 2, 3)).numpy()
                fn_b = (~pred & gt).sum(dim=(1, 2, 3)).numpy()
                for b in range(images.size(0)):
                    i = int(meta[b][0].item())
                    tp[i] += tp_b[b]; fp[i] += fp_b[b]; fn[i] += fn_b[b]
        iou_pi = tp / np.maximum(1, tp + fp + fn)
        dice_pi = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
        rows.append({
            "model": name, "mode": "tta_3way",
            "iou": round(float(iou_pi.mean()), 6),
            "dice": round(float(dice_pi.mean()), 6),
            "boundary_iou": float("nan"),
            "metric": "per_image_aggregated",
        })
        print(f"       tta_3way  IoU={iou_pi.mean():.4f}  "
              f"(delta {100 * (iou_pi.mean() - m_iou):+.2f}% vs identity)")

    out = OUT / "r4_tta.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f"[R4] -> {out}")


# ---------------------------------------------------------------------------
# R5 — Ensemble
# ---------------------------------------------------------------------------

def r5_ensemble(models, cfg, device, split="val"):
    _ensure_out()
    loader, samples = _val_loader(cfg, split=split)
    n_img = len(samples)
    tp = np.zeros(n_img, dtype=np.int64)
    fp = np.zeros(n_img, dtype=np.int64)
    fn = np.zeros(n_img, dtype=np.int64)

    print(f"[R5] ensemble of {list(models.keys())}")
    with torch.no_grad():
        for images, masks, meta in loader:
            images = images.to(device)
            # Sequential forward to avoid holding 3 activation graphs
            probs = None
            for model in models.values():
                p = torch.sigmoid(model(images))
                probs = p if probs is None else probs + p
            probs = probs / len(models)
            pred = (probs > 0.5).cpu()
            gt = (masks > 0.5).cpu()
            tp_b = (pred & gt).sum(dim=(1, 2, 3)).numpy()
            fp_b = (pred & ~gt).sum(dim=(1, 2, 3)).numpy()
            fn_b = (~pred & gt).sum(dim=(1, 2, 3)).numpy()
            for b in range(images.size(0)):
                i = int(meta[b][0].item())
                tp[i] += tp_b[b]; fp[i] += fp_b[b]; fn[i] += fn_b[b]

    iou_pi = tp / np.maximum(1, tp + fp + fn)
    prec_pi = tp / np.maximum(1, tp + fp)
    rec_pi = tp / np.maximum(1, tp + fn)

    dice_pi = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
    rows = [{
        "model": "ensemble_3",
        "n_images": n_img,
        "iou": round(float(iou_pi.mean()), 6),
        "dice": round(float(dice_pi.mean()), 6),
        "precision": round(float(prec_pi.mean()), 6),
        "recall": round(float(rec_pi.mean()), 6),
        "metric": "per_image_aggregated",
    }]
    out = OUT / "r5_ensemble.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f"[R5] ensemble IoU={rows[0]['iou']:.4f}")
    print(f"[R5] -> {out}")


# ---------------------------------------------------------------------------
# R6 — Failure taxonomy
# ---------------------------------------------------------------------------

def r6_failures(models, cfg, device, split="val", n_worst=5):
    """Find the N worst tiles per model (memory-safe via min-heap).

    Previous version stored per-tile images/masks/probs for all 5184 tiles,
    which caused CUDA OOM. This version only keeps the N worst tiles.
    """
    _ensure_out()
    (OUT / "r6_failures").mkdir(exist_ok=True)

    import heapq
    from torch.utils.data import DataLoader

    # Use pin_memory=False and small batch to avoid OOM while FDM is active
    root = repo_root() / cfg["data"]["root"]
    all_s = list_inria_samples(root, "train", require_masks=True)
    _, samples = spatial_split_by_city(
        all_s, val_city=cfg["data"].get("val_city", "kitsap")
    )
    ds = InriaTiledDataset(
        samples,
        tile_size=int(cfg["data"]["tile_size"]),
        overlap=int(cfg["data"]["inference_overlap"]),
    )
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    all_rows = []
    for name, model in models.items():
        print(f"[R6] {name} — collecting per-tile IoU")
        # Min-heap of (iou, tiebreak, payload_dict). Only keep N worst.
        heap = []
        counter = 0
        with torch.no_grad():
            for images, masks, meta in loader:
                probs = torch.sigmoid(model(images.to(device))).cpu()
                for b in range(images.size(0)):
                    p = probs[b, 0]
                    g = masks[b, 0]
                    pred = (p > 0.5).float()
                    tp = ((pred > 0) & (g > 0)).sum().item()
                    fp = ((pred > 0) & (g == 0)).sum().item()
                    fn = ((pred == 0) & (g > 0)).sum().item()
                    # Both-empty tiles have IoU=1 (perfect match), not 0.
                    if (tp + fp + fn) == 0:
                        iou = 1.0
                    else:
                        iou = tp / (tp + fp + fn)
                    gt_pixels = int((g > 0.5).sum().item())
                    # "Informative failures": require GT buildings (skip empty),
                    # skip near-perfect (iou>0.95) and total-miss (iou<0.02).
                    if gt_pixels == 0 or iou < 0.02 or iou > 0.95:
                        counter += 1
                        continue
                    # MAX-heap of (iou, ...) -> store as (-iou, ...) so the
                    # largest iou is on top; pop it to keep the N smallest (worst).
                    heapq.heappush(heap, (-iou, counter, {
                        "iou": iou,
                        "img_idx": int(meta[b][0].item()),
                        "y": int(meta[b][1].item()),
                        "x": int(meta[b][2].item()),
                        "img": images[b].clone(),
                        "gt": g.numpy().copy(),
                        "prob": p.numpy().copy(),
                    }))
                    counter += 1
                    if len(heap) > n_worst:
                        heapq.heappop(heap)
                    counter += 1
                    if len(heap) > n_worst:
                        heapq.heappop(heap)
        # heap has the N worst (highest -iou = lowest iou)
        worst = sorted([item[2] for item in heap], key=lambda d: d["iou"])
        k = len(worst)
        if k == 0:
            print(f"       (no informative failures found for {name})")
            continue

        fig, axes = plt.subplots(k, 3, figsize=(9, 3 * k),
                                 constrained_layout=True)
        if k == 1:
            axes = axes.reshape(1, -1)
        for i, t in enumerate(worst):
            img = t["img"].permute(1, 2, 0).numpy().clip(0, 1)
            axes[i, 0].imshow(img)
            axes[i, 0].set_title(f"Input (img {t['img_idx']}, IoU={t['iou']:.3f})")
            axes[i, 1].imshow(t["gt"], cmap="gray", vmin=0, vmax=1)
            axes[i, 1].set_title("GT")
            axes[i, 2].imshow(t["prob"], cmap="gray", vmin=0, vmax=1)
            axes[i, 2].set_title("Pred prob")
            for a in axes[i]:
                a.axis("off")
            all_rows.append({
                "model": name, "rank": i + 1,
                "iou": round(t["iou"], 6),
                "image_idx": t["img_idx"], "y": t["y"], "x": t["x"],
            })

        png = OUT / "r6_failures" / f"{name}_top{n_worst}.png"
        try:
            fig.savefig(png, dpi=120, bbox_inches="tight")
        except OSError as e:
            # Windows locks the file if it is open in a photo viewer.
            # Fall back to a timestamped name so the run can complete.
            import time as _time
            alt = png.with_name(png.stem + "_" + _time.strftime("%Y%m%d_%H%M%S") + ".png")
            print(f"       [warn] {png.name} locked ({e}); saving as {alt.name}")
            fig.savefig(alt, dpi=120, bbox_inches="tight")
            png = alt
        plt.close(fig)
        print(f"       -> {png}")

    out = OUT / "r6_failures.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_rows[0].keys())
        w.writeheader(); w.writerows(all_rows)
    print(f"[R6] -> {out}")


# ---------------------------------------------------------------------------
# R7 — Size-stratified IoU
# ---------------------------------------------------------------------------

def r7_size_stratified(models, cfg, device, split="val"):
    _ensure_out()
    loader, _ = _val_loader(cfg, split=split)
    bins = ["small(<500px2)", "medium(500-5000)", "large(>5000)"]
    data = {name: {b: {"tp": 0, "fp": 0, "fn": 0} for b in bins} for name in models}

    with torch.no_grad():
        for images, masks, _meta in loader:
            images_dev = images.to(device)
            # Sequential forward
            probs = {}
            for name, m in models.items():
                probs[name] = torch.sigmoid(m(images_dev)).cpu()
            for b in range(images.size(0)):
                gt = (masks[b, 0].numpy() > 0.5).astype(np.uint8)
                if gt.sum() == 0:
                    continue
                _, n = ndi.label(gt)
                if n == 0:
                    continue
                sizes = ndi.sum(gt, ndi.label(gt)[0], range(1, n + 1))
                mean_size = float(sizes.mean()) if len(sizes) > 0 else 0
                if mean_size < 500:
                    bin_name = "small(<500px2)"
                elif mean_size < 5000:
                    bin_name = "medium(500-5000)"
                else:
                    bin_name = "large(>5000)"

                for name, p in probs.items():
                    pred = (p[b, 0].numpy() > 0.5).astype(np.uint8)
                    tp = int((pred & gt).sum())
                    fp = int((pred & ~gt.astype(bool)).sum())
                    fn = int((~pred.astype(bool) & gt.astype(bool)).sum())
                    data[name][bin_name]["tp"] += tp
                    data[name][bin_name]["fp"] += fp
                    data[name][bin_name]["fn"] += fn

    rows = []
    for name in models:
        for b in bins:
            d = data[name][b]
            iou = d["tp"] / max(1, d["tp"] + d["fp"] + d["fn"])
            rows.append({
                "model": name, "size_bin": b,
                "iou": round(float(iou), 6),
                "tp": d["tp"], "fp": d["fp"], "fn": d["fn"],
            })
            print(f"[R7] {name:10s} {b:20s} IoU={iou:.4f}")
    out = OUT / "r7_size_stratified.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f"[R7] -> {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Extended evaluation (R1-R7).")
    parser.add_argument("--split", default="val", choices=("val", "holdout"))
    parser.add_argument("--city-sample", type=int, default=5)
    parser.add_argument("--only", type=str, default=None,
                        help="Comma-separated subset, e.g. 'r2,r3'")
    parser.add_argument("--fast", action="store_true",
                        help="Skip R1, R4, R5 (run R2, R3, R6, R7 only)")
    parser.add_argument("--skip-r1", action="store_true")
    parser.add_argument("--skip-tta", action="store_true")
    parser.add_argument("--skip-ensemble", action="store_true")
    parser.add_argument("--models", type=str, default=None,
                        help="Comma-separated subset of models, e.g. 'segformer'")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[init] device={device}")
    cfg = load_config(CONFIGS["segformer"])
    models = _load_models(device)
    if args.models:
        wanted = [m.strip() for m in args.models.split(",")]
        models = {k: v for k, v in models.items() if k in wanted}
    print(f"[init] loaded: {list(models.keys())}")

    only = set(args.only.split(",")) if args.only else None

    def run(key):
        if only is not None:
            return key in only
        if args.fast and key in ("r1", "r4", "r5"):
            return False
        if args.skip_r1 and key == "r1":
            return False
        if args.skip_tta and key == "r4":
            return False
        if args.skip_ensemble and key == "r5":
            return False
        return True

    t0 = time.time()
    if run("r1"):
        r1_per_city(models, cfg, device, n_per_city=args.city_sample)
    if run("r2"):
        r2_threshold_sweep(models, cfg, device, split=args.split)
    if run("r3"):
        r3_bootstrap_ci(models, cfg, device, split=args.split)
    if run("r4"):
        r4_tta(models, cfg, device, split=args.split)
    if run("r5"):
        r5_ensemble(models, cfg, device, split=args.split)
    if run("r6"):
        r6_failures(models, cfg, device, split=args.split)
    if run("r7"):
        r7_size_stratified(models, cfg, device, split=args.split)
    print(f"\n[done] total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()







