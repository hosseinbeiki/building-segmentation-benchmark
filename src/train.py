"""Training entry point for U-Net, U-Net++, and SegFormer.

Examples
--------
Train from a YAML config::

    python -m src.train --config configs/unet.yaml

Quick end-to-end sanity check on synthetic data (no download needed)::

    python -m src.train --dry-run

Windows note
------------
``DataLoader(num_workers > 0)`` requires that the entry point be guarded by
``if __name__ == "__main__":``.  That is done at the bottom of this file.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from .config import load_config, repo_root
from .data import build_dataloaders, make_synthetic_inria
from .losses import build_loss
from .metrics import all_metrics
from .models import build_model, count_params, model_size_mb


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _try_resume(model: nn.Module, optimizer, scheduler, scaler, ckpt_dir: Path):
    """Load last.pt if present.

    Returns
    -------
    (last_epoch, best_metric, best_epoch)
        last_epoch  : last completed epoch (0 if no checkpoint)
        best_metric : best metric value seen so far (-inf if unknown)
        best_epoch  : epoch at which that value was achieved (-1 if unknown)
    """
    last = Path(ckpt_dir) / "last.pt"
    if not last.exists():
        return 0, -float("inf"), -1
    try:
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"[resume] Cannot load {last}: {e}. Starting fresh.")
        return 0, -float("inf"), -1

    model.load_state_dict(ckpt["model"])
    if "optimizer" in ckpt and ckpt["optimizer"] is not None:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
        except Exception as e:
            print(f"[resume] optimizer state mismatch: {e}")
    if "scheduler" in ckpt and ckpt["scheduler"] is not None:
        try:
            scheduler.load_state_dict(ckpt["scheduler"])
        except Exception as e:
            print(f"[resume] scheduler state mismatch: {e}")
    if "scaler" in ckpt and ckpt["scaler"] is not None:
        try:
            scaler.load_state_dict(ckpt["scaler"])
        except Exception as e:
            print(f"[resume] scaler state mismatch: {e}")

    epoch = int(ckpt.get("epoch", 0))
    best_metric = float(ckpt.get("best_metric", -float("inf")))
    best_epoch = int(ckpt.get("best_epoch", -1))
    print(f"[resume] Resumed from {last} at epoch {epoch} "
          f"(best_metric={best_metric:.4f} at epoch {best_epoch}).")
    return epoch, best_metric, best_epoch


# ---------------------------------------------------------------------------
# LR schedule: linear warmup + cosine decay, per optimizer step
# ---------------------------------------------------------------------------

def _warmup_cosine(optimizer, warmup_steps: int, total_steps: int) -> LambdaLR:
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# One training epoch
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader,
    loss_fn: nn.Module,
    optimizer,
    scaler: GradScaler,
    scheduler,
    device: torch.device,
    amp: bool,
    grad_accum_steps: int,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    optimizer.zero_grad(set_to_none=True)

    for step, (images, masks) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with autocast("cuda", enabled=amp):
            logits = model(images)
            loss = loss_fn(logits, masks)
            loss_scaled = loss / grad_accum_steps

        scaler.scale(loss_scaled).backward()
        total_loss += float(loss.item())
        n_batches += 1

        if (step + 1) % grad_accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

    if n_batches > 0 and n_batches % grad_accum_steps != 0:
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

    return total_loss / max(1, n_batches)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def validate(model: nn.Module, loader, device: torch.device) -> dict[str, float]:
    model.eval()
    agg: dict[str, list[float]] = {}
    for images, masks, _meta in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(images)
        batch = all_metrics(logits, masks)
        for k, v in batch.items():
            agg.setdefault(k, []).append(float(v))
    return {k: float(np.mean(vs)) for k, vs in agg.items()} if agg else {}


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def fit(cfg: dict, device: torch.device, max_epochs: int | None = None) -> dict:
    train_cfg = cfg.get("training", {})
    epochs = int(max_epochs if max_epochs is not None else train_cfg.get("epochs", 50))
    amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    grad_accum = max(1, int(train_cfg.get("grad_accum_steps", 1)))
    seed = int(train_cfg.get("seed", 42))

    set_seed(seed)

    # --- Model ---
    model = build_model(cfg).to(device)
    n_params = count_params(model)
    size_mb = model_size_mb(model)

    # --- Data ---
    loaders = build_dataloaders(cfg)
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    # --- Loss / optim / sched ---
    loss_fn = build_loss(cfg).to(device)
    lr = float(train_cfg.get("lr", 1e-4))
    wd = float(train_cfg.get("weight_decay", 1e-4))
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=wd)

    steps_per_epoch = max(1, len(train_loader) // grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_epochs = int(train_cfg.get("warmup_epochs", 1))
    warmup_steps = steps_per_epoch * warmup_epochs
    scheduler = _warmup_cosine(optimizer, warmup_steps, total_steps)

    scaler = GradScaler("cuda", enabled=amp)

    # Resume from last.pt if present
    resume_epoch = 0
    best_metric_from_ckpt = -float("inf")
    best_epoch_from_ckpt = -1
    if train_cfg.get("resume", True):
        ckpt_dir_early = Path(cfg.get("output", {}).get("checkpoints_dir", "checkpoints"))
        if not ckpt_dir_early.is_absolute():
            ckpt_dir_early = repo_root() / ckpt_dir_early
        log_dir_early = Path(cfg.get("output", {}).get("logs_dir", "logs"))
        if not log_dir_early.is_absolute():
            log_dir_early = repo_root() / log_dir_early
        if (log_dir_early / "summary.json").exists():
            raise RuntimeError(
                f"A COMPLETED run already exists for '{cfg['model']['name']}' "
                f"({log_dir_early / 'summary.json'}). Resuming would continue it and "
                f"overwrite best.pt / metrics.csv. For a new experiment give it a new "
                f"`model.name` (checkpoint and log dirs derive from it); to deliberately "
                f"retrain, delete the old checkpoint and log dirs or set training.resume: false "
                f"after backing them up."
            )
        resume_epoch, best_metric_from_ckpt, best_epoch_from_ckpt = _try_resume(
            model, optimizer, scheduler, scaler, ckpt_dir_early
        )

    # --- Output paths ---
    out_cfg = cfg.get("output", {})
    ckpt_dir = Path(out_cfg.get("checkpoints_dir", "checkpoints"))
    log_dir = Path(out_cfg.get("logs_dir", "logs"))
    if not ckpt_dir.is_absolute():
        ckpt_dir = repo_root() / ckpt_dir
    if not log_dir.is_absolute():
        log_dir = repo_root() / log_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    metrics_csv = log_dir / "metrics.csv"
    fieldnames = [
        "epoch", "train_loss", "lr",
        "val_iou", "val_dice", "val_precision", "val_recall", "val_boundary_iou",
        "epoch_time_s", "best_so_far",
    ]
    if resume_epoch > 0 and metrics_csv.exists():
        pass  # resuming an interrupted run: keep the history already logged
    else:
        with metrics_csv.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    # --- Early stopping ---
    es_cfg = train_cfg.get("early_stopping", {}) or {}
    patience = int(es_cfg.get("patience", 10))
    monitor = es_cfg.get("monitor", "val_iou")
    mode = es_cfg.get("mode", "max")
    assert mode in ("max", "min"), f"Invalid early-stopping mode: {mode}"

    best_metric = -float("inf") if mode == "max" else float("inf")
    best_epoch = -1
    epochs_no_improve = 0
    epochs_run = 0

    # If resumed from a checkpoint, restore the historical best metric
    if best_epoch_from_ckpt >= 0:
        best_metric = best_metric_from_ckpt
        best_epoch = best_epoch_from_ckpt
        print(f"[resume] Restoring best_metric={best_metric:.4f} (epoch {best_epoch}).")

    print(f"[init] model={cfg['model']['name']}  params={n_params:,}  size={size_mb:.2f} MB  device={device}")
    print(f"[init] train_batches/epoch={len(train_loader)}  val_batches={len(val_loader)}  epochs={epochs}  amp={amp}")

    for epoch in range(1, epochs + 1):
        if epoch <= resume_epoch:
            continue
        epochs_run = epoch
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, loss_fn, optimizer, scaler, scheduler, device, amp, grad_accum
        )
        val_metrics = validate(model, val_loader, device) if val_loader is not None else {}
        elapsed = time.time() - t0

        current_lr = optimizer.param_groups[0]["lr"]

        # Current monitored value (e.g. monitor="val_iou" -> "iou")
        current = val_metrics.get(monitor.replace("val_", ""), float("nan"))

        improved = False
        if not math.isnan(current):
            if (mode == "max" and current > best_metric) or (mode == "min" and current < best_metric):
                best_metric = current
                best_epoch = epoch
                epochs_no_improve = 0
                improved = True
                torch.save({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "cfg": cfg,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best_metric": best_metric,
                    "best_epoch": best_epoch,
                }, ckpt_dir / "best.pt")
            else:
                epochs_no_improve += 1

        row = {
            "epoch": epoch,
            "train_loss": f"{train_loss:.6f}",
            "lr": f"{current_lr:.6e}",
            "val_iou": f"{val_metrics.get('iou', float('nan')):.6f}",
            "val_dice": f"{val_metrics.get('dice', float('nan')):.6f}",
            "val_precision": f"{val_metrics.get('precision', float('nan')):.6f}",
            "val_recall": f"{val_metrics.get('recall', float('nan')):.6f}",
            "val_boundary_iou": f"{val_metrics.get('boundary_iou', float('nan')):.6f}",
            "epoch_time_s": f"{elapsed:.1f}",
            "best_so_far": "yes" if improved else "",
        }
        with metrics_csv.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

        print(
            f"[ep {epoch:03d}/{epochs}] loss={train_loss:.4f} "
            f"val_iou={val_metrics.get('iou', float('nan')):.4f} "
            f"val_bIoU={val_metrics.get('boundary_iou', float('nan')):.4f} "
            f"lr={current_lr:.2e} t={elapsed:.1f}s"
            + ("  *best*" if improved else "")
        )

        # Crash-safe checkpoint after every epoch
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "cfg": cfg,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_metric": best_metric,
            "best_epoch": best_epoch,
        }, ckpt_dir / "last.pt")

        if epochs_no_improve >= patience:
            print(f"[early-stop] no improvement for {patience} epochs. Stopping at epoch {epoch}.")
            break

    torch.save({
        "epoch": epochs_run,
        "model": model.state_dict(),
        "cfg": cfg,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
    }, ckpt_dir / "last.pt")

    summary = {
        "model": cfg["model"]["name"],
        "params": int(n_params),
        "size_mb": float(size_mb),
        "best_epoch": int(best_epoch),
        "best_metric": float(best_metric),
        "metric_name": monitor,
        "device": str(device),
        "epochs_run": int(epochs_run),
        "checkpoints_dir": str(ckpt_dir),
        "logs_dir": str(log_dir),
    }
    (log_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] best_{monitor}={best_metric:.4f} at epoch {best_epoch}")
    return summary


# ---------------------------------------------------------------------------
# Dry-run config (no download, tiny model/data)
# ---------------------------------------------------------------------------

def _build_dry_run_config() -> dict:
    return {
        "model": {
            "name": "unet_dryrun",
            "arch": "Unet",
            "encoder": "resnet18",
            "encoder_weights": None,
            "in_channels": 3,
            "classes": 1,
        },
        "training": {
            "epochs": 2,
            "batch_size": 2,
            "num_workers": 0,
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "scheduler": "cosine",
            "warmup_epochs": 0,
            "amp": True,
            "grad_accum_steps": 1,
            "early_stopping": {"patience": 10, "monitor": "val_iou", "mode": "max"},
            "seed": 42,
            "resume": False,
        },
        "data": {
            "dataset": "inria",
            "root": "data/synthetic_inria",
            "tile_size": 128,
            "inference_overlap": 32,
            "val_fraction": 0.2,
            "val_city": "kitsap",
            "augmentation": {
                "hflip": 0.5, "vflip": 0.5, "rotate90": 0.5,
                "color_jitter": {"brightness": 0.1, "contrast": 0.1,
                                 "saturation": 0.1, "hue": 0.02},
            },
        },
        "loss": {"bce_weight": 0.5, "dice_weight": 0.5},
        "output": {
            "checkpoints_dir": "checkpoints/dryrun",
            "logs_dir": "logs/dryrun",
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train a building segmentation model.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Use a tiny synthetic dataset (no download).")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of epochs.")
    parser.add_argument("--device", type=str, default=None, help="cuda|cpu (auto by default).")
    args = parser.parse_args()

    if args.dry_run:
        root = repo_root() / "data" / "synthetic_inria"
        if not (root / "train" / "images").exists():
            print(f"[dry-run] building synthetic dataset at {root}")
            make_synthetic_inria(root, n_train=5, n_test=2, size=320, seed=42)
        cfg = _build_dry_run_config()
    elif args.config:
        cfg = load_config(args.config)
    else:
        parser.error("Provide --config <path> or --dry-run.")

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"[init] device={device}")
    fit(cfg, device=device, max_epochs=args.epochs)


if __name__ == "__main__":
    main()


