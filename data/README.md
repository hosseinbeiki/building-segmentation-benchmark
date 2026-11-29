# Data
## Expected layout

```
data/
|-- raw/
|   |-- inria/                      # Inria Aerial Image Labeling
|   |   |-- train/
|   |   |   |-- images/             # 180 tiles, 5 cities
|   |   |   `-- gt/
|   |   |-- test/                   # official test (no public GT)
|   |   |   `-- images/
|   |   `-- test_holdout/           # cross-city holdout (Vienna + Tyrol-W)
|   |       |-- images/             # 72 tiles (copied from train/)
|   |       `-- gt/                 # 72 masks
|-- processed/                      # cached 512x512 PNG tiles
`-- splits/                         # spatial split manifests (tracked separately)
```

## Source

- **Inria Aerial Image Labeling** - <https://project.inria.fr/aerialimagelabeling/>
  (free registration for the official download; a HuggingFace mirror was
  also used during development).

## How `test_holdout/` is created

The official `train/` folder contains 5 cities:
`austin`, `chicago`, `kitsap`, `tyrol-w`, `vienna`. This benchmark
**reserves** `vienna` and `tyrol-w` as the cross-city holdout - they are
copied (not moved) to `test_holdout/` by:

```
python scripts/prepare_holdout.py
```

The remaining 3 cities (`austin`, `chicago`, `kitsap`) are split
spatially: `kitsap` -> val, `austin + chicago` -> train. See
`docs/split.md` for exact filenames.

> `prepare_holdout.py` resolves source and destination paths from the
> top-level config (`cfg["data"]["root"]`), so `DATA_DIR` in `.env` is
> respected.

## Processed tiles

`data/processed/inria/train/{images,gt}/*.png` are 512x512 tiles (stride
512, no overlap) produced by:

```
python -m src.prepare_tiles
```

The training loop auto-detects these and uses them (about 100x faster
than re-decoding 5000x5000 `.tif` files). If missing, training falls
back to raw `.tif` with random crops - slower but functionally identical.
