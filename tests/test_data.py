"""Unit tests for src/data.py using the synthetic Inria generator."""
import random

import numpy as np
import pytest
import torch
from PIL import Image

from src.data import (
    INRIA_CITIES,
    InriaTiledDataset,
    InriaTrainDataset,
    augment_pair,
    color_jitter_tensor,
    list_inria_samples,
    make_synthetic_inria,
    sliding_window_tiles,
    spatial_split_by_city,
    HOLDOUT_CITIES,
    TRAIN_CITIES,
    check_city_roles,
    verify_pretiled_cities,
    list_holdout_samples,
)


def test_sliding_window_covers_image():
    h = w = 1024
    ts, ov = 512, 64
    tiles = sliding_window_tiles(h, w, ts, ov)
    assert len(tiles) >= 4
    covered = np.zeros((h, w), dtype=bool)
    for y, x in tiles:
        assert 0 <= y <= h - ts and 0 <= x <= w - ts
        covered[y:y + ts, x:x + ts] = True
    assert covered.all(), "Every pixel must be covered by at least one tile."


def test_sliding_window_invalid_overlap():
    with pytest.raises(ValueError):
        sliding_window_tiles(100, 100, 64, 64)


def test_augment_pair_preserves_shape():
    img = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
    mask = np.random.randint(0, 2, (256, 256), dtype=np.uint8)
    out_img, out_mask = augment_pair(img, mask, random.Random(0))
    assert out_img.shape == img.shape
    assert out_mask.shape == mask.shape


def test_color_jitter_stays_in_range():
    t = torch.rand(3, 64, 64)
    out = color_jitter_tensor(t, random.Random(0))
    assert out.shape == t.shape
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0


def test_synthetic_generator_and_split(tmp_path):
    root = tmp_path / "inria"
    make_synthetic_inria(root, n_train=5, n_test=2, size=320, seed=7)
    samples = list_inria_samples(root, "train", require_masks=True)
    assert len(samples) == 5
    cities = {s.city for s in samples}
    assert "kitsap" in cities
    train, val = spatial_split_by_city(samples, val_city="kitsap")
    # austin + chicago train, kitsap val; vienna + tyrol-w are holdout -> excluded
    assert len(val) == 1 and len(train) == 2
    assert {s.city for s in train} == {"austin", "chicago"}


def test_train_dataset_returns_correct_tensors(tmp_path):
    root = tmp_path / "inria"
    make_synthetic_inria(root, n_train=5, n_test=1, size=512, seed=3)
    samples = list_inria_samples(root, "train", require_masks=True)
    ds = InriaTrainDataset(samples, tile_size=256, seed=42)
    img, mask = ds[0]
    assert img.shape == (3, 256, 256)
    assert mask.shape == (1, 256, 256)
    assert img.dtype == torch.float32 and mask.dtype == torch.float32
    assert float(img.min()) >= 0.0 and float(img.max()) <= 1.0
    assert set(torch.unique(mask).tolist()) <= {0.0, 1.0}


def test_tiled_dataset_returns_meta(tmp_path):
    root = tmp_path / "inria"
    make_synthetic_inria(root, n_train=2, n_test=1, size=640, seed=11)
    samples = list_inria_samples(root, "train", require_masks=True)
    ds = InriaTiledDataset(samples, tile_size=256, overlap=32)
    assert len(ds) > 0
    img, mask, meta = ds[0]
    assert img.shape == (3, 256, 256)
    assert mask.shape == (1, 256, 256)
    assert meta.shape == (3,)
    assert meta.dtype == torch.long


def test_tiled_dataset_without_masks(tmp_path):
    root = tmp_path / "inria"
    make_synthetic_inria(root, n_train=1, n_test=1, size=640, seed=5)
    # Delete the test GT to simulate an unlabeled split
    for p in (root / "test" / "gt").glob("*"):
        p.unlink()
    samples = list_inria_samples(root, "test", require_masks=False)
    assert len(samples) == 1 and samples[0].mask_path is None
    ds = InriaTiledDataset(samples, tile_size=256, overlap=32)
    img, mask, meta = ds[0]
    assert mask.sum().item() == 0.0


# ---------------------------------------------------------------------------
# Leakage guards: holdout cities must never reach train/val
# ---------------------------------------------------------------------------

def _fake_samples(cities):
    from pathlib import Path
    from src.data import InriaSample
    return [InriaSample(Path(f"{c}{i}.tif"), Path(f"{c}{i}.tif"), c)
            for c in cities for i in (1, 2)]


def test_holdout_cities_excluded_even_if_present_in_train_dir():
    samples = _fake_samples(INRIA_CITIES)          # all 5 cities "on disk"
    train, val = spatial_split_by_city(samples)
    assert {s.city for s in train} == set(TRAIN_CITIES)
    assert {s.city for s in val} == {"kitsap"}
    assert not ({s.city for s in train + val} & set(HOLDOUT_CITIES))


def test_train_cities_none_still_excludes_holdout_and_val():
    train, val = spatial_split_by_city(_fake_samples(INRIA_CITIES), train_cities=None)
    assert {s.city for s in train} == {"austin", "chicago"}


def test_overlapping_city_roles_raise():
    with pytest.raises(ValueError):
        check_city_roles(["austin", "vienna"], "kitsap", HOLDOUT_CITIES)
    with pytest.raises(ValueError):
        check_city_roles(TRAIN_CITIES, "vienna", HOLDOUT_CITIES)
    with pytest.raises(ValueError):
        spatial_split_by_city(_fake_samples(INRIA_CITIES), val_city="austin")


def test_stale_pretiled_set_with_holdout_city_is_rejected(tmp_path):
    import json
    (tmp_path / "manifest.json").write_text(json.dumps({
        "austin1_0000_0000": {"city": "austin"},
        "vienna3_0000_0000": {"city": "vienna"},
    }))
    with pytest.raises(RuntimeError, match="vienna"):
        verify_pretiled_cities(tmp_path, TRAIN_CITIES)


def test_clean_pretiled_set_and_missing_manifest(tmp_path):
    import json
    with pytest.raises(FileNotFoundError):
        verify_pretiled_cities(tmp_path, TRAIN_CITIES)
    (tmp_path / "manifest.json").write_text(json.dumps({"a": {"city": "chicago"}}))
    verify_pretiled_cities(tmp_path, TRAIN_CITIES)   # no exception


def test_list_holdout_samples(tmp_path):
    ho = tmp_path / "test_holdout"
    for sub in ("images", "gt"):
        (ho / sub).mkdir(parents=True)
    for name in ("vienna1.tif", "tyrol-w2.tif"):
        (ho / "images" / name).write_bytes(b"")
        (ho / "gt" / name).write_bytes(b"")
    (ho / "images" / "vienna9.tif").write_bytes(b"")      # no gt -> skipped
    samples = list_holdout_samples(tmp_path)
    assert {s.city for s in samples} == {"vienna", "tyrol-w"}
    assert len(samples) == 2


def test_list_holdout_samples_rejects_other_cities(tmp_path):
    ho = tmp_path / "test_holdout"
    for sub in ("images", "gt"):
        (ho / sub).mkdir(parents=True)
        (ho / sub / "austin1.tif").write_bytes(b"")
    with pytest.raises(ValueError):
        list_holdout_samples(tmp_path)
    with pytest.raises(FileNotFoundError):
        list_holdout_samples(tmp_path / "missing")
