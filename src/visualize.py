"""Render comparison figures for the README (deliverable D4).

Three panels per figure:
    [ input image | ground truth | prediction ]

Optional overlay figure (TP/FP/FN color map on top of the input).

Examples
--------
Dry-run (uses the checkpoint from ``python -m src.train --dry-run``)::

    python -m src.visualize --dry-run

Real checkpoint::

    python -m src.visualize --config configs/unet.yaml \
        --checkpoint checkpoints/unet/best.pt --split val --n-samples 4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display needed
import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import repo_root
from .data import InriaTiledDataset, list_inria_samples
from .evaluate import load_checkpoint


# ---------------------------------------------------------------------------
# Core rendering helpers
# ---------------------------------------------------------------------------

def _chw_to_hwc(img_t: torch.Tensor) -> np.ndarray:
    """CHW float tensor in [0, 1] -> HWC uint8."""
    arr = img_t.detach().cpu().clamp(0.0, 1.0).numpy()
    if arr.ndim == 3:
        arr = arr.transpose(1, 2, 0)
    return (arr * 255.0).round().astype(np.uint8)


def _hw_to_uint8(mask_t: torch.Tensor) -> np.ndarray:
    arr = mask_t.detach().cpu()
    if arr.ndim == 3:
        arr = arr.squeeze(0)
    return (arr.clamp(0, 1).numpy() * 255).astype(np.uint8)


def render_comparison(
    image_chw: torch.Tensor,
    gt_hw: torch.Tensor,
    pred_hw: torch.Tensor,
    title: str = "",
) -> "plt.Figure":
    """Build a 1x3 comparison figure (input | GT | prediction)."""
    img = _chw_to_hwc(image_chw)
    gt = _hw_to_uint8(gt_hw)
    pred = _hw_to_uint8(pred_hw)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
    axes[0].imshow(img)
    axes[0].set_title("Input")
    axes[1].imshow(gt, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Ground truth")
    axes[2].imshow(pred, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title("Prediction")
    for ax in axes:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    return fig


def render_overlay(
    image_chw: torch.Tensor,
    gt_hw: torch.Tensor,
    pred_hw: torch.Tensor,
    title: str = "",
) -> "plt.Figure":
    """Overlay TP (green), FP (red), FN (blue) on the input image."""
    img = _chw_to_hwc(image_chw).astype(np.float32) / 255.0
    gt = (_hw_to_uint8(gt_hw) > 127).astype(np.uint8)
    pred = (_hw_to_uint8(pred_hw) > 127).astype(np.uint8)

    tp = (gt == 1) & (pred == 1)
    fp = (gt == 0) & (pred == 1)
    fn = (gt == 1) & (pred == 0)

    overlay = img.copy()
    overlay[tp] = 0.5 * img[tp] + 0.5 * np.array([0.0, 1.0, 0.0])
    overlay[fp] = 0.5 * img[fp] + 0.5 * np.array([1.0, 0.0, 0.0])
    overlay[fn] = 0.5 * img[fn] + 0.5 * np.array([0.0, 0.3, 1.0])

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
    axes[0].imshow(img)
    axes[0].set_title("Input")
    axes[1].imshow(overlay)
    axes[1].set_title("Overlay  (TP=green  FP=red  FN=blue)")
    for ax in axes:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=11)
    return fig


# ---------------------------------------------------------------------------
# High-level: pull N samples, render, save
# ---------------------------------------------------------------------------

def _save(fig: "plt.Figure", path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def generate_figures(
    model: torch.nn.Module,
    samples: list,
    tile_size: int,
    device: torch.device,
    out_dir: Path,
    model_name: str,
    split: str,
    n_samples: int = 4,
) -> list[Path]:
    """Render ``n_samples`` evenly spaced tiles; return the list of saved paths."""
    ds = InriaTiledDataset(samples, tile_size=tile_size, overlap=0)
    if len(ds) == 0:
        return []

    n = min(n_samples, len(ds))
    idxs = np.linspace(0, len(ds) - 1, num=n, dtype=int).tolist()

    written: list[Path] = []
    for k, idx in enumerate(idxs):
        img, gt, _meta = ds[idx]
        img_b = img.unsqueeze(0).to(device)
        logits = model(img_b)
        pred = (torch.sigmoid(logits)[0] > 0.5).float().cpu()

        title = f"{model_name}  •  {split}  •  tile {idx}"
        fig = render_comparison(img, gt, pred, title=title)
        cmp_path = out_dir / f"{model_name}_{split}_{k:03d}_compare.png"
        _save(fig, cmp_path)
        written.append(cmp_path)

        fig2 = render_overlay(img, gt, pred, title=title)
        ov_path = out_dir / f"{model_name}_{split}_{k:03d}_overlay.png"
        _save(fig2, ov_path)
        written.append(ov_path)

    return written


# ---------------------------------------------------------------------------
# Dry-run
# ---------------------------------------------------------------------------

def _dry_run() -> None:
    from .data import make_synthetic_inria

    root = repo_root() / "data" / "synthetic_inria"
    if not (root / "train" / "images").exists():
        print(f"[dry-run] building synthetic dataset at {root}")
        make_synthetic_inria(root, n_train=5, n_test=2, size=320, seed=42)

    ckpt_path = repo_root() / "checkpoints" / "dryrun" / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Dry-run checkpoint not found: {ckpt_path}. "
            "Run `python -m src.train --dry-run` first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint(ckpt_path, device=device)

    train_samples = list_inria_samples(root, "train", require_masks=True)
    val_samples = [s for s in train_samples if s.city == "kitsap"] or train_samples
    out_dir = repo_root() / "results" / "figures"
    tile_size = int(cfg["data"].get("tile_size", 128))

    paths = generate_figures(
        model=model, samples=val_samples, tile_size=tile_size,
        device=device, out_dir=out_dir,
        model_name=cfg["model"]["name"], split="val", n_samples=2,
    )
    for p in paths:
        print(f"[dry-run] wrote {p.relative_to(repo_root()).as_posix()}")
    print(f"[dry-run] {len(paths)} figure(s) generated.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate comparison figures.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--n-samples", type=int, default=4)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        _dry_run()
        return

    if not args.checkpoint:
        parser.error("Provide --checkpoint (or use --dry-run).")

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model, cfg = load_checkpoint(args.checkpoint, device=device)

    root = Path(cfg["data"]["root"])
    if not root.is_absolute():
        root = repo_root() / root
    if args.split == "val":
        all_train = list_inria_samples(root, "train", require_masks=True)
        val_city = cfg["data"].get("val_city", "kitsap")
        samples = [s for s in all_train if s.city == val_city]
    elif args.split == "test":
        samples = list_inria_samples(root, "test", require_masks=False)
    else:
        samples = list_inria_samples(root, "train", require_masks=True)
    if not samples:
        parser.error(f"No samples found for split '{args.split}' under {root}.")

    out_dir = repo_root() / "results" / "figures"
    paths = generate_figures(
        model=model, samples=samples,
        tile_size=int(cfg["data"].get("tile_size", 512)),
        device=device, out_dir=out_dir,
        model_name=cfg["model"]["name"], split=args.split,
        n_samples=args.n_samples,
    )
    for p in paths:
        print(f"[viz] wrote {p.relative_to(repo_root()).as_posix()}")
    print(f"[viz] {len(paths)} figure(s) generated.")


if __name__ == "__main__":
    main()
