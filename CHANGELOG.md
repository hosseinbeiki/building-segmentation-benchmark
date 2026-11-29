# Changelog

All notable changes to this benchmark, with dates in ISO format.
Corrections of earlier mistakes are listed explicitly.

## [Unreleased] - current

### Fixed (post-review)
- **Latency numbers in §7.1** now come from a single dedicated benchmark
  (`src/benchmark_latency.py`; 10 warmup + 50 timed iterations, per-iter
  `torch.cuda.synchronize()`, median reported). Earlier numbers were from
  an exploratory run and are not reproducible.

- **SAM ViT-B compute stats** (93.7 M params, 357.6 MB, 2766.7 MB encoder
  peak memory) are now measured by `src/measure_sam_and_compare.py` and
  stored in `results/compute.json`.

- **SAM vs. trained models** is now compared on the *identical 100 tiles*
  (`results/extended/segformer_on_sam_100_tiles.json`: SegFormer IoU =
  0.7575 on those tiles). Earlier comparisons used the full-holdout 0.719
  against a 100-tile SAM number and were therefore not apples-to-apples.

### Corrected (metric artifact)
- **TTA result was reversed.** Earlier drafts reported "3-way flip TTA
  *hurts* SegFormer by −5.8 %". This was an artifact of comparing TTA's
  per-image IoU against a per-tile baseline. On the same per-image metric
  (72 holdout images), TTA *improves* IoU from 0.7137 to 0.7285
  (**+2.1 %**). `results/extended/r4_tta_holdout.csv` and
  `r4_tta_val.csv` reflect the corrected computation.

- **Ensemble result was smaller than reported.** Earlier drafts reported
  "uniform ensembling hurts −13.7 %". Same metric-mismatch: uniform
  ensemble (per-image IoU = 0.6705) is **−6.0 %** vs SegFormer alone
  (0.7137) — not −13.7 %. See `results/extended/r5_ensemble_holdout.csv`.

- **Bootstrap CI for SegFormer−U-Net and SegFormer−U-Net++** is now
  computed with the *paired* variant (same resampling index vector for
  both models per iteration) on the holdout split. Updated deltas:
  +0.136 [+0.111, +0.164] and +0.129 [+0.114, +0.145].
  See `results/extended/r3_bootstrap_ci_holdout.json`.

- **U-Net vs U-Net++ comparison** is now backed by per-image holdout IoU
  (0.578 and 0.585, gap 0.007 on the same 72 images) rather than the
  earlier per-tile/full-holdout gap that read 0.604/0.614. The 0.007 gap
  is within seed noise; the README no longer claims a clear winner.

### Cleanup
- Removed `results/archive/sam_zeroshot_25tiles_deprecated.json`
  (superseded by the 100-tile run).
- Removed dry-run-only figures under `results/figures/`.
- Added `scripts/prepare_holdout.py` (creates `data/raw/inria/test_holdout/`
  from `data/raw/inria/train/` for Vienna + Tyrol-W).
- Extended `README.md` §11 with reproducible commands for holdout,
  SAM, latency, FLOPs, and multi-seed.
- `extended_eval._val_loader` now resolves the holdout path from
  `cfg["data"]["root"]`, honoring `DATA_DIR` in `.env`.

### Config
- `epochs: 50` is now consistent across all `configs/*.yaml`. This is a
  *ceiling*, not a tuned parameter — every training run stopped earlier
  via early stopping (per-run `epochs_run` in README §7.0).
