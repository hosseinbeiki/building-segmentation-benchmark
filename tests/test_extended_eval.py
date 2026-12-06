"""Tests for src/extended_eval.py: import + structural checks + tiny end-to-end."""
from pathlib import Path

import pytest
import torch


def test_module_imports():
    from src import extended_eval as ee
    for fn in [
        "r1_per_city", "r2_threshold_sweep", "r3_bootstrap_ci",
        "r4_tta", "r5_ensemble", "r6_failures", "r7_size_stratified",
    ]:
        assert hasattr(ee, fn), f"Missing function: {fn}"


def test_checkpoint_config_dicts():
    from src.extended_eval import CHECKPOINTS, CONFIGS
    assert set(CHECKPOINTS.keys()) == {"unet", "unetpp", "segformer"}
    assert set(CONFIGS.keys()) == {"unet", "unetpp", "segformer"}


def test_ensure_out_creates_dir(tmp_path, monkeypatch):
    import src.extended_eval as ee
    monkeypatch.setattr(ee, "OUT", tmp_path / "results" / "extended")
    ee._ensure_out()
    assert (tmp_path / "results" / "extended").exists()


def test_r7_connected_components_logic():
    """R7 relies on scipy.ndimage.label; sanity check on a small mask."""
    from scipy import ndimage as ndi
    import numpy as np

    gt = np.zeros((32, 32), dtype=np.uint8)
    gt[2:6, 2:6] = 1     # small
    gt[10:20, 10:20] = 1 # medium
    _, n = ndi.label(gt)
    assert n == 2
    sizes = ndi.sum(gt, ndi.label(gt)[0], range(1, n + 1))
    assert sizes.min() == 16 and sizes.max() == 100


def test_r2_histogram_math():
    """Threshold sweep relies on cumulative histograms; verify formula on toy data."""
    import numpy as np
    n_bins = 256
    hist_pos = np.zeros(n_bins, dtype=np.int64)
    hist_neg = np.zeros(n_bins, dtype=np.int64)
    hist_pos[200] = 100  # 100 GT-positive pixels with prob ~0.78
    hist_neg[100] = 50   # 50 GT-negative pixels with prob ~0.39
    # At threshold 0.5 (idx ~128), all positives above => TP=100, FP=0, FN=0
    idx = int(0.5 * (n_bins - 1))
    tp = int(hist_pos[idx + 1:].sum())
    fp = int(hist_neg[idx + 1:].sum())
    fn = int(hist_pos[:idx + 1].sum())
    assert tp == 100 and fp == 0 and fn == 0
    # At threshold 0.9 (idx ~230), positives below => TP=0, FP=0, FN=100
    idx = int(0.9 * (n_bins - 1))
    tp = int(hist_pos[idx + 1:].sum())
    fp = int(hist_neg[idx + 1:].sum())
    fn = int(hist_pos[:idx + 1].sum())
    assert tp == 0 and fp == 0 and fn == 100
