"""Tests for scripts/aggregate_multiseed.py (pure Python, no torch needed)."""
import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "aggregate_multiseed", Path(__file__).resolve().parents[1] / "scripts" / "aggregate_multiseed.py"
)
agg = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(agg)


def _entry(name, v_iou, h_iou):
    m = lambda iou: {"iou": iou, "dice": 0.7, "boundary_iou": 0.4, "precision": 0.8, "recall": 0.7}
    return {"model": name, "val": m(v_iou), "val_hd95": 100.0, "holdout": m(h_iou), "holdout_hd95": 110.0}


def test_parse_name():
    assert agg.parse_name("unet") == ("unet", 42)
    assert agg.parse_name("segformer_seed2024") == ("segformer", 2024)
    with pytest.raises(ValueError):
        agg.parse_name("resnet_seed1")


def test_aggregate_mean_std_and_per_seed():
    entries = [_entry("unet", 0.6218, 0.6218), _entry("unet_seed123", 0.6378, 0.6378),
               _entry("unet_seed2024", 0.5808, 0.5808)]
    s = agg.aggregate(entries)["unet"]["holdout"]["iou"]
    assert s["n_seeds"] == 3
    assert s["mean"] == 0.6135 and s["std"] == 0.0294          # sample std (ddof=1)
    assert s["per_seed"] == {"42": 0.6218, "123": 0.6378, "2024": 0.5808}
    assert s["min"] == 0.5808 and s["max"] == 0.6378


def test_compare_legacy_detects_difference(tmp_path, capsys):
    summary = agg.aggregate([_entry("unet", 0.60, 0.61)])
    legacy = {"unet": {"v_iou": {"per_seed": {"42": 0.60}}, "h_iou": {"per_seed": {"42": 0.70}}}}
    p = tmp_path / "legacy.json"
    p.write_text(__import__("json").dumps(legacy))
    assert agg.compare_legacy(summary, p, 6e-4) == 1
    assert "DIFF unet holdout.iou" in capsys.readouterr().out


def test_compare_legacy_hd95_rounding_is_tolerated(tmp_path):
    entry = _entry("unet", 0.6, 0.6)
    entry["holdout_hd95"] = 71.22                      # stored with 2 decimals
    summary = agg.aggregate([entry])
    legacy = {"unet": {"h_hd95": {"per_seed": {"42": 71.2163}}}}   # older 4-decimal value
    p = tmp_path / "legacy.json"
    p.write_text(__import__("json").dumps(legacy))
    assert agg.compare_legacy(summary, p, 6e-4) == 0
