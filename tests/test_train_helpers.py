"""Lightweight tests for src/train.py helpers (no actual training)."""
import math

import pytest

from src.train import _build_dry_run_config, _warmup_cosine, set_seed


def test_dry_run_config_shape() -> None:
    cfg = _build_dry_run_config()
    assert cfg["model"]["name"] == "unet_dryrun"
    assert cfg["model"]["encoder_weights"] is None
    assert cfg["training"]["epochs"] >= 1
    assert cfg["data"]["tile_size"] > 0
    assert "bce_weight" in cfg["loss"] and "dice_weight" in cfg["loss"]


def test_warmup_cosine_endpoints() -> None:
    # Dummy optimizer with one param group (requires_grad param)
    import torch
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=1.0)
    sched = _warmup_cosine(opt, warmup_steps=2, total_steps=10)

    lrs = []
    for _ in range(11):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()

    # Warmup: lr should rise from 0 toward base lr
    assert lrs[0] == pytest.approx(0.0, abs=1e-6)
    assert lrs[2] == pytest.approx(1.0, abs=1e-3)  # after warmup, full lr
    # Cosine decay: last lr should be near 0
    assert lrs[-1] == pytest.approx(0.0, abs=1e-3)


def test_set_seed_is_deterministic() -> None:
    import random
    import numpy as np
    import torch

    set_seed(123)
    a = (random.random(), float(np.random.rand()), torch.rand(1).item())
    set_seed(123)
    b = (random.random(), float(np.random.rand()), torch.rand(1).item())
    assert a == pytest.approx(b)


def test_dry_run_config_never_resumes():
    assert _build_dry_run_config()["training"]["resume"] is False
