# Data Split Documentation

Exact image lists for all three splits are machine-readable in this directory:
`train.txt`, `val.txt`, `test_holdout.txt` (plain text, one filename per line),
and `split.json` (structured, includes city breakdown).

## Summary

| Split | Cities | Files | Purpose |
|---|---|---|---|
| **Train** | austin, chicago | **71** | Model fitting |
| **Validation** | kitsap | **36** | Hyperparameter + model selection |
| **Test holdout** | vienna, tyrol-w | **72** | Final held-out evaluation (never seen) |

**Total: 179 image+GT pairs**, all from the Inria Aerial Image Labeling dataset.

## How the roles are enforced

The city roles are fixed in `src/data.py` (`TRAIN_CITIES = (austin, chicago)`,
`VAL_CITY = kitsap`, `HOLDOUT_CITIES = (vienna, tyrol-w)`) and repeated as
`train_cities` / `holdout_cities` in every config. `spatial_split_by_city`
uses an allow-list, raises `ValueError` if the three roles overlap, and never
returns a holdout-city image in train or val. `build_dataloaders` additionally
rejects a pre-tiled train set (`data/processed/.../manifest.json`) that
contains any city outside `train_cities`. Hence it does not matter whether the
Vienna / Tyrol-W files still sit in `train/` or were moved to `test_holdout/`.
Tests: `tests/test_data.py` (holdout-exclusion and manifest checks).

## Why a spatial (not random) split?

A random 80/20 split of tiles would leak information: adjacent 512x512 tiles
of the same scene appear in both train and val, so the model could memorize a
region rather than learn transferable features. By splitting by city, we ensure
that no scene is shared between splits -- every val and holdout image comes
from a different city with different urban layouts, vegetation, and lighting.

This is a harder evaluation than random splitting, and it is the right one for
measuring generalization.

## Why 71 training images instead of 72?

**Data source.** The Inria images were downloaded from the Hugging Face mirror
`blanchon/INRIA-Aerial-Image-Labeling`, not from the official Inria site.

**Excluded file.** `austin4.tif` could not be downloaded completely:

- Three attempts, each stopping at about 40 MB of the roughly 71 MB file. The
  downloader (`aria2c`) gave up at 57% on the last attempt.
- One partial copy (40.7 MB) was left on disk; it was deleted so that it could
  not be used by accident.
- We chose to exclude the image instead of training on a truncated file.

**Impact:** 71 instead of 72 images (1.4% fewer). No conclusion in this
benchmark depends on a single training tile; the model still sees Austin
(35 images) and Chicago (36 images). The exclusion is documented here rather
than hidden, so that the exact data used is reproducible.

## Why Vienna + Tyrol-W as holdout?

The official Inria test set (bellingham, blagoevgrad, innsbruck, sfo, tyrol-e)
has no public ground truth -- it is held for the competition leaderboard.

To provide a genuine out-of-distribution test that anyone can reproduce, we
instead used two cities from the official Inria `train/` folder that we
reserved from training:

- **vienna** (36 images + GT)
- **tyrol-w** (36 images + GT)

These cities have different building patterns from austin/chicago/kitsap:
European-style urban morphology, denser clusters, different roof materials.
The models never saw them during training or validation.

## Known caveats

- **The holdout is easier than val.** Kitsap (val) IoU is ~0.69 for SegFormer,
  while holdout IoU is ~0.72. This is counter-intuitive but reproducible:
  Kitsap happens to be a harder domain (more varied vegetation, sparser
  buildings). We surface this explicitly rather than hide it -- see section
  8.1 of the main README.

- **The val set has only 36 images.** All metric means are computed per-tile
  (5,184 tiles), which gives ample statistical power for the relative
  comparison via bootstrap confidence intervals. But absolute IoU values on
  just 36 source images have non-trivial sampling noise; this is why we report
  bootstrap CIs rather than point estimates alone.

## Reproducing this split

    from pathlib import Path
    from src.config import repo_root
    from src.data import list_inria_samples, spatial_split_by_city

    root = repo_root() / "data" / "raw" / "inria"
    train_all = list_inria_samples(root, "train", require_masks=True)
    train_split, val_split = spatial_split_by_city(train_all, val_city="kitsap")

    holdout_imgs = sorted((root / "test_holdout" / "images").glob("*.tif"))
    holdout_gt   = {p.name: p for p in (root / "test_holdout" / "gt").glob("*.tif")}
    holdout_pairs = [(i, holdout_gt[i.name]) for i in holdout_imgs if i.name in holdout_gt]

    print(len(train_split), len(val_split), len(holdout_pairs))
    # -> 71 36 72
