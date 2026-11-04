"""Tests for src/visualize.py (rendering helpers + end-to-end dry-run)."""
from pathlib import Path

import pytest
import torch

from src.config import repo_root
from src.data import make_synthetic_inria
from src.evaluate import load_checkpoint
from src.models import build_model
from src.visualize import generate_figures, render_comparison, render_overlay


@pytest.fixture(scope="module")
def synthetic_ckpt(tmp_path_factory):
    root = tmp_path_factory.mktemp("vizsyn") / "inria"
    make_synthetic_inria(root, n_train=5, n_test=1, size=320, seed=1)
    cfg = {
        "model": {
            "name": "unet_test",
            "arch": "Unet",
            "encoder": "resnet18",
            "encoder_weights": None,
            "in_channels": 3,
            "classes": 1,
        },
        "training": {"batch_size": 1, "num_workers": 0, "seed": 1},
        "data": {
            "dataset": "inria",
            "root": str(root),
            "tile_size": 128,
            "inference_overlap": 0,
            "val_city": "kitsap",
            "augmentation": {},
        },
        "loss": {"bce_weight": 0.5, "dice_weight": 0.5},
    }
    model = build_model(cfg)
    ckpt = tmp_path_factory.mktemp("vizckpt") / "best.pt"
    torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": 1}, ckpt)
    return ckpt, cfg, root


def test_render_comparison_returns_figure() -> None:
    img = torch.rand(3, 64, 64)
    gt = (torch.rand(1, 64, 64) > 0.5).float()
    pred = (torch.rand(1, 64, 64) > 0.5).float()
    fig = render_comparison(img, gt[0], pred[0], title="t")
    assert fig is not None
    assert len(fig.axes) == 3


def test_render_overlay_returns_figure() -> None:
    img = torch.rand(3, 64, 64)
    gt = (torch.rand(1, 64, 64) > 0.5).float()
    pred = (torch.rand(1, 64, 64) > 0.5).float()
    fig = render_overlay(img, gt[0], pred[0], title="t")
    assert fig is not None
    assert len(fig.axes) == 2


def test_generate_figures_writes_files(synthetic_ckpt, tmp_path) -> None:
    ckpt, cfg, root = synthetic_ckpt
    device = torch.device("cpu")
    model, loaded_cfg = load_checkpoint(ckpt, device=device)
    from src.data import list_inria_samples
    samples = list_inria_samples(root, "train", require_masks=True)
    out_dir = tmp_path / "figs"
    paths = generate_figures(
        model=model, samples=samples, tile_size=128,
        device=device, out_dir=out_dir,
        model_name="unet_test", split="val", n_samples=2,
    )
    assert len(paths) == 4  # 2 samples * (compare + overlay)
    for p in paths:
        assert p.exists() and p.stat().st_size > 1000


def test_persist_stores_relative_path_after_fix(tmp_path) -> None:
    """persist() should not embed an absolute path in results/*."""
    from src.evaluate import persist

    ckpt = repo_root() / "checkpoints" / "dryrun" / "best.pt"
    if not ckpt.exists():
        pytest.skip("dry-run checkpoint not present; run `python -m src.train --dry-run` first.")

    cfg = {
        "model": {
            "name": "unet_dryrun",
            "arch": "Unet",
            "encoder": "resnet18",
            "encoder_weights": None,
            "in_channels": 3,
            "classes": 1,
        },
    }
    model = build_model(cfg)
    metrics = {
        "model": "unet_dryrun", "split": "val", "n_tiles": 1,
        "iou": 0.5, "dice": 0.5, "precision": 0.5, "recall": 0.5,
        "boundary_iou": 0.5, "inference_ms_per_tile": 1.0, "total_time_s": 0.1,
    }
    csv_path, json_path = persist(metrics, model, ckpt, results_dir=tmp_path)

    import json as _json
    rec = _json.loads(json_path.read_text(encoding="utf-8"))[0]
    assert "checkpoint" in rec
    assert not Path(rec["checkpoint"]).is_absolute(), f"Absolute path leaked: {rec['checkpoint']}"
