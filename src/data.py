"""Dataset, tiling, and dataloaders for Inria Aerial Image Labeling.

Expected directory layout (see data/README.md)::

    data/raw/inria/
        train/
            images/   *.tif   (filenames encode city: austin1.tif, ...)
            gt/       *.tif
        test/
            images/   *.tif
            gt/       *.tif   (optional; only if released for the split)

All paths in the config are relative to the repo root unless absolute.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

INRIA_CITIES: tuple[str, ...] = ("austin", "chicago", "kitsap", "tyrol-w", "vienna")

# Fixed city roles (see docs/split.md). These are enforced in code, not by the
# physical layout of the data directory: whatever sits in ``train/`` on disk,
# Vienna and Tyrol-W can never be used for training or for model selection.
TRAIN_CITIES: tuple[str, ...] = ("austin", "chicago")
VAL_CITY: str = "kitsap"
HOLDOUT_CITIES: tuple[str, ...] = ("vienna", "tyrol-w")
IMAGE_EXTS: frozenset[str] = frozenset({".tif", ".tiff", ".png", ".jpg", ".jpeg"})


# ---------------------------------------------------------------------------
# Sample listing and spatial split
# ---------------------------------------------------------------------------

@dataclass
class InriaSample:
    image_path: Path
    mask_path: Optional[Path]
    city: str


def _list_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def _city_of(stem: str) -> str:
    for city in INRIA_CITIES:
        if stem.startswith(city):
            return city
    return "unknown"


def list_inria_samples(root: Path, split: str, require_masks: bool = True) -> list[InriaSample]:
    """Enumerate samples for ``split='train'`` or ``split='test'``."""
    images_dir = root / split / "images"
    gt_dir = root / split / "gt"

    images = _list_files(images_dir)
    if not images:
        return []
    if require_masks and not gt_dir.exists():
        raise FileNotFoundError(f"Missing ground-truth dir: {gt_dir}")

    samples: list[InriaSample] = []
    for img_path in images:
        mask_path: Optional[Path] = None
        if gt_dir.exists():
            for ext in IMAGE_EXTS:
                candidate = gt_dir / (img_path.stem + ext)
                if candidate.exists():
                    mask_path = candidate
                    break
        if mask_path is None and require_masks:
            continue
        samples.append(InriaSample(image_path=img_path, mask_path=mask_path, city=_city_of(img_path.stem)))
    return samples


def check_city_roles(
    train_cities: Iterable[str],
    val_city: str,
    holdout_cities: Iterable[str],
) -> None:
    """Raise ``ValueError`` unless train, val and holdout city sets are disjoint."""
    train_set, holdout_set = set(train_cities), set(holdout_cities)
    clashes = []
    if train_set & holdout_set:
        clashes.append(f"train/holdout overlap: {sorted(train_set & holdout_set)}")
    if val_city in holdout_set:
        clashes.append(f"val city '{val_city}' is a holdout city")
    if val_city in train_set:
        clashes.append(f"val city '{val_city}' is also a train city")
    if clashes:
        raise ValueError("Invalid city roles: " + "; ".join(clashes))


def spatial_split_by_city(
    samples: list[InriaSample],
    val_city: str = VAL_CITY,
    train_cities: Optional[Iterable[str]] = TRAIN_CITIES,
    holdout_cities: Iterable[str] = HOLDOUT_CITIES,
) -> tuple[list[InriaSample], list[InriaSample]]:
    """Split by city with an explicit allow-list.

    * ``val``   = all samples of ``val_city``;
    * ``train`` = samples whose city is in ``train_cities``
      (``None`` means: every city that is neither ``val_city`` nor holdout);
    * samples of ``holdout_cities`` are never returned in either list, even if
      they are physically present in the ``train/`` directory.

    The three city sets must be disjoint (``ValueError`` otherwise), and the
    returned lists are re-checked so that no holdout city can leak through.
    """
    holdout = tuple(holdout_cities)
    train_allow = None if train_cities is None else tuple(train_cities)
    check_city_roles(train_allow or (), val_city, holdout)

    train = [
        s for s in samples
        if s.city not in holdout
        and s.city != val_city
        and (train_allow is None or s.city in train_allow)
    ]
    val = [s for s in samples if s.city == val_city]

    leaked = {s.city for s in train + val} & set(holdout)
    assert not leaked, f"Holdout cities leaked into train/val: {sorted(leaked)}"
    assert not ({s.image_path.stem for s in train} & {s.image_path.stem for s in val}), \
        "Train and val share images."
    return train, val


def list_holdout_samples(root: Path) -> list[InriaSample]:
    """Samples of the cross-city holdout (``<root>/test_holdout/{images,gt}``).

    Created by ``scripts/prepare_holdout.py``. Only Vienna / Tyrol-W images
    are accepted (``ValueError`` otherwise).
    """
    ho = Path(root) / "test_holdout"
    img_dir, gt_dir = ho / "images", ho / "gt"
    if not img_dir.exists() or not gt_dir.exists():
        raise FileNotFoundError(
            f"{ho} not found. Run `python scripts/prepare_holdout.py` first."
        )
    gts = {p.name: p for p in gt_dir.glob("*.tif")}
    samples = []
    for ip in sorted(img_dir.glob("*.tif")):
        if ip.name not in gts:
            continue
        stem = ip.stem.lower()
        city = next((c for c in HOLDOUT_CITIES if stem.startswith(c)), None)
        if city is None:
            raise ValueError(f"{ip.name} is not from a holdout city {HOLDOUT_CITIES}.")
        samples.append(InriaSample(image_path=ip, mask_path=gts[ip.name], city=city))
    if not samples:
        raise FileNotFoundError(f"No image/gt pairs found in {ho}.")
    return samples


def verify_pretiled_cities(tile_root: Path, allowed_cities: Iterable[str]) -> None:
    """Fail loudly if a pre-tiled train set contains tiles from a disallowed city.

    Guards against stale ``data/processed`` directories created by an earlier
    (leaky) run: ``manifest.json`` records the source city of every tile.
    """
    manifest_path = Path(tile_root) / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{manifest_path} missing - cannot verify which cities the pre-tiled "
            f"train set contains. Re-run `python -m src.prepare_tiles`."
        )
    import json as _json

    manifest = _json.loads(manifest_path.read_text(encoding="utf-8"))
    found = {m.get("city", "unknown") for m in manifest.values()}
    bad = found - set(allowed_cities)
    if bad:
        raise RuntimeError(
            f"Pre-tiled train set in {tile_root} contains disallowed cities {sorted(bad)} "
            f"(allowed: {sorted(set(allowed_cities))}). Delete it and re-run "
            f"`python -m src.prepare_tiles`."
        )


# ---------------------------------------------------------------------------
# Image / mask I/O with small per-process cache
# ---------------------------------------------------------------------------

_IMAGE_CACHE: dict[str, np.ndarray] = {}
_CACHE_MAX = 4


def load_image(path: Path) -> np.ndarray:
    """Load an image as ``HxWx3`` uint8 RGB."""
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def load_mask(path: Path) -> np.ndarray:
    """Load a mask as ``HxW`` uint8 in ``{0, 1}``."""
    with Image.open(path) as im:
        arr = np.array(im.convert("L"))
    return (arr > 127).astype(np.uint8)


def _load_image_cached(path: Path) -> np.ndarray:
    """FIFO cache to avoid re-reading the same large image for adjacent tiles."""
    key = str(path)
    if key in _IMAGE_CACHE:
        return _IMAGE_CACHE[key]
    if len(_IMAGE_CACHE) >= _CACHE_MAX:
        _IMAGE_CACHE.pop(next(iter(_IMAGE_CACHE)))
    img = load_image(path)
    _IMAGE_CACHE[key] = img
    return img


def _image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        w, h = im.size
    return h, w


# ---------------------------------------------------------------------------
# Tiling
# ---------------------------------------------------------------------------

def sliding_window_tiles(h: int, w: int, tile_size: int, overlap: int) -> list[tuple[int, int]]:
    """Top-left coordinates ``(y, x)`` of sliding-window tiles covering an image."""
    if overlap >= tile_size:
        raise ValueError(f"overlap ({overlap}) must be < tile_size ({tile_size})")
    stride = tile_size - overlap

    def positions(total: int) -> list[int]:
        if total <= tile_size:
            return [0]
        ps = list(range(0, total - tile_size + 1, stride))
        if ps[-1] != total - tile_size:
            ps.append(total - tile_size)
        return ps

    return [(y, x) for y in positions(h) for x in positions(w)]


# ---------------------------------------------------------------------------
# Augmentation (paired, numpy)
# ---------------------------------------------------------------------------

def augment_pair(
    img: np.ndarray,
    mask: np.ndarray,
    rng: random.Random,
    hflip: float = 0.5,
    vflip: float = 0.5,
    rotate90: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply paired geometric augmentation to ``(img, mask)``."""
    if rng.random() < hflip:
        img = img[:, ::-1]
        mask = mask[:, ::-1]
    if rng.random() < vflip:
        img = img[::-1, :]
        mask = mask[::-1, :]
    if rng.random() < rotate90:
        k = rng.choice([1, 2, 3])
        img = np.rot90(img, k)
        mask = np.rot90(mask, k)
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)


def color_jitter_tensor(
    tensor: torch.Tensor,
    rng: random.Random,
    brightness: float = 0.1,
    contrast: float = 0.1,
    saturation: float = 0.1,
    hue: float = 0.02,
) -> torch.Tensor:
    """Mild color jitter on a ``CHW`` float tensor in [0, 1]."""
    if brightness > 0:
        tensor = tensor * (1.0 + rng.uniform(-brightness, brightness))
    if contrast > 0:
        mean = tensor.mean(dim=(1, 2), keepdim=True)
        tensor = (tensor - mean) * (1.0 + rng.uniform(-contrast, contrast)) + mean
    if saturation > 0:
        gray = tensor.mean(dim=0, keepdim=True)
        tensor = (tensor - gray) * (1.0 + rng.uniform(-saturation, saturation)) + gray
    if hue > 0:
        shift = rng.uniform(-hue, hue) / 255.0
        tensor = tensor + shift
    return tensor.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Tensor conversion
# ---------------------------------------------------------------------------

def _to_tensor_image(img: np.ndarray) -> torch.Tensor:
    """HWC uint8 [0, 255] -> CHW float [0, 1]."""
    t = torch.from_numpy(img.astype(np.float32) / 255.0)
    return t.permute(2, 0, 1).contiguous()


def _to_tensor_mask(mask: np.ndarray) -> torch.Tensor:
    """HW uint8 -> 1HW float."""
    return torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).contiguous()


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class InriaTrainDataset(Dataset):
    """Random-crop training dataset (one random tile per call)."""

    def __init__(self, samples: list[InriaSample], tile_size: int = 512, seed: int = 42, aug_cfg: Optional[dict] = None):
        if not samples:
            raise ValueError("Empty training sample list.")
        self.samples = samples
        self.tile_size = tile_size
        self.seed = seed
        self.aug_cfg = aug_cfg or {}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s = self.samples[idx]
        img = _load_image_cached(s.image_path)
        mask = load_mask(s.mask_path) if s.mask_path else np.zeros(img.shape[:2], dtype=np.uint8)

        h, w = img.shape[:2]
        ts = self.tile_size
        if h < ts or w < ts:
            img = np.pad(img, ((0, max(0, ts - h)), (0, max(0, ts - w)), (0, 0)), mode="reflect")
            mask = np.pad(mask, ((0, max(0, ts - h)), (0, max(0, ts - w))), mode="reflect")
            h, w = img.shape[:2]

        rng = random.Random(self.seed + idx)
        y = rng.randrange(0, h - ts + 1)
        x = rng.randrange(0, w - ts + 1)
        img = img[y:y + ts, x:x + ts]
        mask = mask[y:y + ts, x:x + ts]

        hf = self.aug_cfg.get("hflip", 0.5)
        vf = self.aug_cfg.get("vflip", 0.5)
        r9 = self.aug_cfg.get("rotate90", 0.5)
        img, mask = augment_pair(img, mask, rng, hflip=hf, vflip=vf, rotate90=r9)

        img_t = _to_tensor_image(img)
        jitter_cfg = self.aug_cfg.get("color_jitter")
        if jitter_cfg:
            img_t = color_jitter_tensor(img_t, rng, **jitter_cfg)

        return img_t, _to_tensor_mask(mask)


class InriaTiledDataset(Dataset):
    """Deterministic sliding-window tiling dataset for validation / inference."""

    def __init__(self, samples: list[InriaSample], tile_size: int = 512, overlap: int = 64):
        self.samples = samples
        self.tile_size = tile_size
        self.overlap = overlap
        self.tiles: list[tuple[int, int, int]] = []
        for i, s in enumerate(samples):
            h, w = _image_size(s.image_path)
            for (y, x) in sliding_window_tiles(h, w, tile_size, overlap):
                self.tiles.append((i, y, x))

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sample_idx, y, x = self.tiles[idx]
        s = self.samples[sample_idx]
        ts = self.tile_size

        img = _load_image_cached(s.image_path)
        h, w = img.shape[:2]
        th, tw = min(ts, h - y), min(ts, w - x)
        patch = img[y:y + th, x:x + tw]
        if th < ts or tw < ts:
            patch = np.pad(patch, ((0, ts - th), (0, ts - tw), (0, 0)), mode="reflect")
        img_t = _to_tensor_image(patch)

        if s.mask_path is not None:
            mask = load_mask(s.mask_path)
            mh, mw = min(ts, mask.shape[0] - y), min(ts, mask.shape[1] - x)
            m_patch = mask[y:y + mh, x:x + mw]
            if mh < ts or mw < ts:
                m_patch = np.pad(m_patch, ((0, ts - mh), (0, ts - mw)), mode="reflect")
        else:
            m_patch = np.zeros((ts, ts), dtype=np.uint8)

        meta = torch.tensor([sample_idx, y, x], dtype=torch.long)
        return img_t, _to_tensor_mask(m_patch), meta


# ---------------------------------------------------------------------------
# Fast pre-tiled train dataset (reads 512x512 PNG tiles from data/processed/)
# ---------------------------------------------------------------------------

class InriaPreTiledTrainDataset(Dataset):
    """Read pre-tiled 512x512 PNGs (100x faster than loading raw 75 MB tifs)."""

    def __init__(self, tile_root: Path, seed: int = 42, aug_cfg: Optional[dict] = None):
        self.tile_root = Path(tile_root)
        self.img_dir = self.tile_root / "images"
        self.gt_dir = self.tile_root / "gt"
        if not self.img_dir.exists():
            raise FileNotFoundError(f"Pre-tiled images dir missing: {self.img_dir}")
        self.tiles = sorted(self.img_dir.glob("*.png"))
        if not self.tiles:
            raise FileNotFoundError(f"No .png tiles in {self.img_dir}")
        self.seed = seed
        self.aug_cfg = aug_cfg or {}

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path = self.tiles[idx]
        gt_path = self.gt_dir / img_path.name
        img = np.array(Image.open(img_path).convert("RGB"))
        mask = (np.array(Image.open(gt_path).convert("L")) > 127).astype(np.uint8)

        rng = random.Random(self.seed + idx)
        hf = self.aug_cfg.get("hflip", 0.5)
        vf = self.aug_cfg.get("vflip", 0.5)
        r9 = self.aug_cfg.get("rotate90", 0.5)
        img, mask = augment_pair(img, mask, rng, hflip=hf, vflip=vf, rotate90=r9)

        img_t = _to_tensor_image(img)
        jitter_cfg = self.aug_cfg.get("color_jitter")
        if jitter_cfg:
            img_t = color_jitter_tensor(img_t, rng, **jitter_cfg)
        return img_t, _to_tensor_mask(mask)


# ---------------------------------------------------------------------------
# Dataloader factory
# ---------------------------------------------------------------------------

def build_dataloaders(cfg: dict, val_city: Optional[str] = None) -> dict:
    """Build train / val / test dataloaders from a loaded config dict."""
    from .config import repo_root

    data_cfg = cfg["data"]
    root = Path(data_cfg["root"])
    if not root.is_absolute():
        root = repo_root() / root

    train_samples = list_inria_samples(root, "train", require_masks=True)
    test_samples = list_inria_samples(root, "test", require_masks=False)
    if not train_samples:
        raise RuntimeError(
            f"No training samples found under {root / 'train' / 'images'}. "
            f"Download Inria or run make_synthetic_inria() for a smoke test."
        )

    val_city = val_city or data_cfg.get("val_city", VAL_CITY)
    train_cities = tuple(data_cfg.get("train_cities", TRAIN_CITIES))
    holdout_cities = tuple(data_cfg.get("holdout_cities", HOLDOUT_CITIES))
    train_split, val_split = spatial_split_by_city(
        train_samples,
        val_city=val_city,
        train_cities=train_cities,
        holdout_cities=holdout_cities,
    )
    if not train_split or not val_split:
        raise RuntimeError(
            f"Spatial split failed: {len(train_split)} train / {len(val_split)} val. "
            f"Ensure filenames encode at least 2 distinct cities including '{val_city}'."
        )

    train_cfg = cfg.get("training", {})
    seed = int(train_cfg.get("seed", 42))
    bs = int(train_cfg.get("batch_size", 8))
    nw = int(train_cfg.get("num_workers", 4))
    ts = int(data_cfg.get("tile_size", 512))
    overlap = int(data_cfg.get("inference_overlap", 64))
    aug = data_cfg.get("augmentation", {})

    processed_root = repo_root() / "data" / "processed" / "inria" / "train"
    if (processed_root / "images").exists():
        n_tiles = len(list((processed_root / "images").glob("*.png")))
        if n_tiles > 0:
            verify_pretiled_cities(processed_root, train_cities)
            print(f"[data] Using PRE-TILED train set ({n_tiles} tiles).")
            train_ds = InriaPreTiledTrainDataset(processed_root, seed=seed, aug_cfg=aug)
        else:
            print(f"[data] Pre-tiled dir empty; using raw images (slow).")
            train_ds = InriaTrainDataset(train_split, tile_size=ts, seed=seed, aug_cfg=aug)
    else:
        print(f"[data] No pre-tiled dir; using raw images (slow).")
        train_ds = InriaTrainDataset(train_split, tile_size=ts, seed=seed, aug_cfg=aug)
    # Optional: cap val to N images for faster epochs (IoU variance is negligible
    # beyond ~10 images). Set `max_val_images: 12` in config to enable.
    max_val = int(data_cfg.get("max_val_images", 0))
    if max_val > 0 and len(val_split) > max_val:
        import random as _random
        rng_v = _random.Random(42)  # fixed for multi-seed fairness
        n_val_total = len(val_split)
        val_split = rng_v.sample(val_split, max_val)
        print(f"[data] Val subsampled to {max_val} images (from {n_val_total} total).")
    val_ds = InriaTiledDataset(val_split, tile_size=ts, overlap=overlap)
    test_ds = InriaTiledDataset(test_samples, tile_size=ts, overlap=overlap) if test_samples else None

    g = torch.Generator().manual_seed(seed)
    # Val/test batch_size=4 accelerates per-image averaging by ~4x while
    # producing identical metrics (all_metrics computes per-image, then mean).
    val_bs = 4
    return {
        "train": DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=True, generator=g),
        "val": DataLoader(val_ds, batch_size=val_bs, shuffle=False, num_workers=nw, pin_memory=True),
        "test": DataLoader(test_ds, batch_size=val_bs, shuffle=False, num_workers=nw, pin_memory=True) if test_ds else None,
    }


# ---------------------------------------------------------------------------
# Synthetic Inria-like dataset (smoke tests without real data)
# ---------------------------------------------------------------------------

def _random_building_image(rng: np.random.Generator, size: int) -> tuple[np.ndarray, np.ndarray]:
    img = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)
    for _ in range(20):
        h = int(rng.integers(20, 80))
        w = int(rng.integers(20, 80))
        y = int(rng.integers(0, size - h))
        x = int(rng.integers(0, size - w))
        mask[y:y + h, x:x + w] = 1
        img[y:y + h, x:x + w, :] = 180
    return img, mask


def make_synthetic_inria(
    root: Path,
    n_train: int = 5,
    n_test: int = 2,
    size: int = 640,
    seed: int = 42,
) -> None:
    """Create a small Inria-like dataset (PNG) for smoke tests without real data."""
    rng = np.random.default_rng(seed)
    root = Path(root)

    train_dir = root / "train"
    (train_dir / "images").mkdir(parents=True, exist_ok=True)
    (train_dir / "gt").mkdir(parents=True, exist_ok=True)
    for i, city in enumerate(INRIA_CITIES[:n_train]):
        img, mask = _random_building_image(rng, size)
        stem = f"{city}{i + 1}"
        Image.fromarray(img).save(train_dir / "images" / f"{stem}.png")
        Image.fromarray(mask * 255).save(train_dir / "gt" / f"{stem}.png")

    test_dir = root / "test"
    (test_dir / "images").mkdir(parents=True, exist_ok=True)
    (test_dir / "gt").mkdir(parents=True, exist_ok=True)
    for i in range(1, n_test + 1):
        img, mask = _random_building_image(rng, size)
        stem = f"inria{20 + i}"
        Image.fromarray(img).save(test_dir / "images" / f"{stem}.png")
        Image.fromarray(mask * 255).save(test_dir / "gt" / f"{stem}.png")




