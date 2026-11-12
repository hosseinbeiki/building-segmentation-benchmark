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

## Why a spatial (not random) split?

A random 80/20 split of tiles would leak information: adjacent 512x512 tiles
of the same scene appear in both train and val, so the model could memorize a
region rather than learn transferable features. By splitting by city, we ensure
that no scene is shared between splits -- every val and holdout image comes
from a different city with different urban layouts, vegetation, and lighting.

This is a harder evaluation than random splitting, and it is the right one for
measuring generalization.

## Why 71 training images instead of 72?

One training image, `austin4.tif`, was **excluded** because all download
attempts failed to complete:

- 3 attempts over 3 different sessions, using two download tools
  (`aria2c --continue=true`, Free Download Manager) and 3 different mirror
  endpoints
- Every attempt stalled at ~40 MB of 71 MB due to intermittent CDN timeouts
  on the `hf-mirror.com` endpoint (the CDN re-directs to AWS `us.aws.cdn.hf.co`,
  which is unreliable from our network)
- We chose not to train on a truncated image (PIL cannot decode incomplete
  `.tif`; training on corrupted pixels would be worse than skipping the image)

**Impact:** 71 instead of 72 = 1.4% shortfall. No conclusion in this benchmark
depends on a single training tile. The model still sees austin (35 images) and
chicago (36 images).

We document this explicitly rather than silently patching the number, because
reproducibility requires honesty about the exact data used.

## Why Vienna + Tyrol-W as holdout?

The official Inria test set (bellingham, blagoevgrad, innsbruck, sfo, tyrol-e)
has no public ground truth -- it is held for the competition leaderboard.

To provide a genuine out-of-distribution test that anyone can reproduce, we
instead used two training cities' siblings -- cities that appear in the official
Inria train/ folder but that we reserved from training:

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
