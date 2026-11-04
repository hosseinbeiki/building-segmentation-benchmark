"""Smoke tests for src/evaluate.py (no real training)."""
from pathlib import Path

import pytest
import torch

from src.config import repo_root
from src.data import build_dataloaders, make_synthetic_inria
from src.evaluate import evaluate_checkpoint, load_checkpoint, persist
from src.models import build_model


@pytest.fixture(scope="module")
def synthetic_ckpt(tmp_path_factory):
    """Create a tiny synthetic dataset + a small checkpoint for testing."""
    root = tmp_path_factory.mktemp("syn") / "inria"
    make_synthetic_inria(root, n_train=5, n_test=2, size=320, seed=42)

    cfg = {
        "model": {
            "name": "unet_test",
            "arch": "Unet",
            "encoder": "resnet18",
            "encoder_weights": None,
            "in_channels": 3,
            "classes": 1,
        },
        "training": {"batch_size": 1, "num_workers": 0, "seed": 42},
        "data": {
            "dataset": "inria",
            "root": str(root),
            "tile_size": 128,
            "inference_overlap": 32,
            "val_city": "kitsap",
            "augmentation": {},
        },
        "loss": {"bce_weight": 0.5, "dice_weight": 0.5},
    }
    model = build_model(cfg)
    ckpt_path = tmp_path_factory.mktemp("ckpt") / "best.pt"
    torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": 1}, ckpt_path)
    return ckpt_path, cfg, root


def test_load_checkpoint_roundtrip(synthetic_ckpt) -> None:
    ckpt_path, cfg, _ = synthetic_ckpt
    device = torch.device("cpu")
    model, loaded_cfg = load_checkpoint(ckpt_path, device=device)
    assert loaded_cfg["model"]["name"] == cfg["model"]["name"]
    assert isinstance(model, torch.nn.Module)
    assert next(model.parameters()).device.type == "cpu"


def test_load_checkpoint_missing_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "nope.pt")


def test_evaluate_checkpoint_returns_metrics(synthetic_ckpt) -> None:
    ckpt_path, cfg, _ = synthetic_ckpt
    device = torch.device("cpu")
    model, loaded_cfg = load_checkpoint(ckpt_path, device=device)
    loaders = build_dataloaders(loaded_cfg)
    m = evaluate_checkpoint(model, loaders["val"], device, split="val")
    for key in ("iou", "dice", "precision", "recall", "boundary_iou"):
        assert key in m
        assert 0.0 <= m[key] <= 1.0
    assert m["n_tiles"] > 0
    assert m["inference_ms_per_tile"] > 0
    assert m["split"] == "val"


def test_persist_writes_csv_and_json(synthetic_ckpt, tmp_path) -> None:
    ckpt_path, cfg, _ = synthetic_ckpt
    device = torch.device("cpu")
    model, loaded_cfg = load_checkpoint(ckpt_path, device=device)
    loaders = build_dataloaders(loaded_cfg)
    m = evaluate_checkpoint(model, loaders["val"], device, split="val")
    m["model"] = cfg["model"]["name"]

    out_dir = tmp_path / "results"
    csv_path, json_path = persist(m, model, ckpt_path, results_dir=out_dir)
    assert csv_path.exists() and json_path.exists()

    import json as _json
    records = _json.loads(json_path.read_text(encoding="utf-8"))
    assert isinstance(records, list) and len(records) == 1
    assert records[0]["model"] == "unet_test"
    assert records[0]["split"] == "val"

    # Append a second time -> two rows
    persist(m, model, ckpt_path, results_dir=out_dir)
    records = _json.loads(json_path.read_text(encoding="utf-8"))
    assert len(records) == 2

    # CSV should have header + 2 rows
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
