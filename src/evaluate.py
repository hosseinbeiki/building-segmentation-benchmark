"""Evaluate a trained checkpoint on a split and persist metrics.

Examples
--------
Evaluate the dry-run checkpoint on the synthetic validation split::

    python -m src.evaluate --dry-run

Evaluate a real checkpoint on the validation split::

    python -m src.evaluate \
        --config configs/unet.yaml \
        --checkpoint checkpoints/unet/best.pt \
        --split val

Outputs
-------
* ``results/metrics.csv``  (append one row per evaluation)
* ``results/metrics.json`` (append one record per evaluation; useful for the README)
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import load_config, repo_root
from .data import build_dataloaders
from .metrics import all_metrics
from .models import build_model, count_params, model_size_mb


_METRIC_KEYS = ("iou", "dice", "precision", "recall", "boundary_iou", "hd95")
_CSV_FIELDS = (
    "model", "split", "n_tiles",
    "iou", "dice", "precision", "recall", "boundary_iou", "hd95",
    "inference_ms_per_tile", "total_time_s",
    "params", "size_mb", "checkpoint",
)


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def load_checkpoint(path: str | Path, device: torch.device | None = None) -> tuple[torch.nn.Module, dict]:
    """Load ``{"model": state_dict, "cfg": dict, "epoch": int}`` and return (model, cfg)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = Path(path)
    if not path.is_absolute():
        path = repo_root() / path
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    ckpt = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt or "cfg" not in ckpt:
        raise ValueError(f"Checkpoint {path} is missing 'model' or 'cfg'.")

    cfg = ckpt["cfg"]
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_checkpoint(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    split: str,
) -> dict:
    """Run model over ``loader``; return metrics + timing."""
    model.eval()
    agg: dict[str, list[float]] = {k: [] for k in _METRIC_KEYS}
    n_tiles = 0
    t0 = time.time()

    for images, masks, _meta in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(images)
        batch = all_metrics(logits, masks)
        for k in _METRIC_KEYS:
            agg[k].append(float(batch[k]))
        n_tiles += int(images.size(0))

    total_time = time.time() - t0
    metrics = {k: float(np.mean(vs)) if vs else float("nan") for k, vs in agg.items()}
    metrics.update({
        "split": split,
        "n_tiles": n_tiles,
        "total_time_s": round(total_time, 3),
        "inference_ms_per_tile": round(1000.0 * total_time / max(1, n_tiles), 3),
    })
    return metrics


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def _append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in _CSV_FIELDS})


def _append_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = []
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                data = [data]
        except json.JSONDecodeError:
            data = []
    data.append(record)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _relpath(path: Path) -> str:
    """Return ``path`` as a POSIX-style path relative to the repo root when possible."""
    try:
        p = Path(path).resolve()
        root = repo_root().resolve()
        rel = p.relative_to(root)
        return rel.as_posix()
    except (ValueError, OSError):
        # Not under repo root: fall back to just the file name.
        return Path(path).name


def persist(metrics: dict, model: torch.nn.Module, checkpoint_path: Path,
            results_dir: Path | None = None) -> tuple[Path, Path]:
    results_dir = results_dir or (repo_root() / "results")
    model_name = metrics.get("model", "unknown")
    row = {
        "model": model_name,
        "split": metrics["split"],
        "n_tiles": metrics["n_tiles"],
        "iou": round(metrics["iou"], 6),
        "dice": round(metrics["dice"], 6),
        "precision": round(metrics["precision"], 6),
        "recall": round(metrics["recall"], 6),
        "boundary_iou": round(metrics["boundary_iou"], 6),
        "hd95": round(metrics.get("hd95", float("nan")), 4),
        "inference_ms_per_tile": metrics["inference_ms_per_tile"],
        "total_time_s": metrics["total_time_s"],
        "params": int(count_params(model)),
        "size_mb": float(model_size_mb(model)),
        "checkpoint": _relpath(checkpoint_path),
    }
    csv_path = results_dir / "metrics.csv"
    json_path = results_dir / "metrics.json"
    _append_csv(csv_path, row)
    _append_json(json_path, row)
    return csv_path, json_path


# ---------------------------------------------------------------------------
# Dry-run helper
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
            f"Run `python -m src.train --dry-run` first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint(ckpt_path, device=device)

    # Build a val loader pointing at the synthetic root, overriding the config.
    cfg = dict(cfg)
    cfg["data"] = dict(cfg["data"])
    cfg["data"]["root"] = str(root)
    cfg["data"]["val_city"] = "kitsap"
    cfg["training"] = dict(cfg.get("training", {}))
    cfg["training"]["num_workers"] = 0

    loaders = build_dataloaders(cfg)
    metrics = evaluate_checkpoint(model, loaders["val"], device, split="val")
    metrics["model"] = cfg["model"]["name"]
    csv_path, json_path = persist(metrics, model, ckpt_path)
    print(f"[dry-run] IoU={metrics['iou']:.4f}  Dice={metrics['dice']:.4f}  "
          f"BoundaryIoU={metrics['boundary_iou']:.4f}  "
          f"{metrics['inference_ms_per_tile']:.2f} ms/tile")
    print(f"[dry-run] wrote {csv_path} and {json_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a segmentation checkpoint.")
    parser.add_argument("--config", type=str, default=None,
                        help="YAML config (only used if --checkpoint's cfg has no data section).")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to .pt file.")
    parser.add_argument("--split", choices=("val", "test", "holdout"), default="val",
                        help="val = Kitsap; holdout = Vienna + Tyrol-W (data/raw/inria/test_holdout).")
    parser.add_argument("--no-persist", action="store_true",
                        help="Print metrics only; do not append to results/metrics.csv|json.")
    parser.add_argument("--device", type=str, default=None, help="cuda|cpu (auto).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Evaluate the dry-run checkpoint on synthetic data.")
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

    if args.config:
        # Override data section from a fresh config if user supplied one.
        fresh = load_config(args.config)
        if "data" in fresh:
            cfg["data"] = fresh["data"]
    if "data" not in cfg:
        parser.error("No 'data' section in checkpoint or --config.")

    if args.split == "holdout":
        from torch.utils.data import DataLoader

        from .data import InriaTiledDataset, list_holdout_samples

        data_cfg = cfg["data"]
        root = Path(data_cfg["root"])
        if not root.is_absolute():
            root = repo_root() / root
        ds = InriaTiledDataset(
            list_holdout_samples(root),
            tile_size=int(data_cfg.get("tile_size", 512)),
            overlap=int(data_cfg.get("inference_overlap", 64)),
        )
        loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)
        split_label = "test_holdout"
    else:
        loaders = build_dataloaders(cfg)
        loader = loaders[args.split]
        split_label = args.split
        if loader is None:
            parser.error(f"No '{args.split}' split available (missing samples).")

    metrics = evaluate_checkpoint(model, loader, device, split=split_label)
    metrics["model"] = cfg["model"]["name"]
    if args.no_persist:
        print(f"[eval] model={metrics['model']} split={split_label} n={metrics['n_tiles']} "
              f"IoU={metrics['iou']:.4f} Dice={metrics['dice']:.4f} "
              f"BoundaryIoU={metrics['boundary_iou']:.4f} (not persisted)")
        return
    csv_path, json_path = persist(metrics, model, Path(args.checkpoint))
    print(f"[eval] model={metrics['model']} split={split_label} n={metrics['n_tiles']} "
          f"IoU={metrics['iou']:.4f} Dice={metrics['dice']:.4f} "
          f"BoundaryIoU={metrics['boundary_iou']:.4f} "
          f"{metrics['inference_ms_per_tile']:.2f} ms/tile")
    print(f"[eval] wrote {csv_path} and {json_path}")


if __name__ == "__main__":
    main()


