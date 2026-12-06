# Changelog

All notable changes to this benchmark, with dates in ISO format.
Corrections of earlier mistakes are listed explicitly.

## [Unreleased] - current

### Changed (data provenance and evaluation scripts)
- `docs/split.md`, README §3 and `data/README.md` now state the data source
  (Hugging Face mirror `blanchon/INRIA-Aerial-Image-Labeling`) and the exact
  reason `austin4.tif` was excluded (three downloads stopped at ~40 of ~71 MB).
- Removed the "torchmetrics-compatible" claims (README, `src/metrics.py`,
  tests): the empty-tile convention (IoU = 1) is a project convention.
- `src.eval_cnn_multiseed` replaced by `src.eval_multiseed`, which evaluates all
  nine checkpoints (resumable, writes `multiseed_eval.json`); new
  `scripts/aggregate_multiseed.py` builds `multiseed_summary.json|csv` and
  checks the per-seed values against the older `all_multiseed_summary.json`.
  The earlier `a1-a4`, `b1`, `b2`, `b4`, `all_multiseed_summary` and
  `cnn_multiseed_eval` files had no generating script and are superseded.
- 3 tests added for the aggregation (79 in total).

### Verified (review round 4)
- Re-training `unet_seed2024` from scratch reproduced the original run exactly
  (best epoch 1, val IoU 0.5823; evaluation val 0.6248 / holdout 0.5808), so no
  numbers changed. `results/runs/` and `docs/figures/val_curves.png` added.

### Fixed (review round 4)
- `src.eval_cnn_multiseed` now saves `cnn_multiseed_eval.json` after every
  model, skips models already evaluated (resumable after an interruption),
  and accepts `--only` / `--force`. Previously nothing was written until all
  four models had finished.
- `src.evaluate --split holdout` did not exist although README §11.5 documented
  it; added (plus `--no-persist`), via the new `list_holdout_samples` helper.
- `train` now refuses to start when a completed run with the same
  `model.name` exists (it previously resumed it silently, overwriting
  `best.pt`), and no longer truncates `metrics.csv` when resuming an
  interrupted run. Dry-run config never resumes.
- Fixed the misleading "Val subsampled ... (from N total)" message.
- `collect_run_summaries.py` skips dry-run runs and never overwrites an
  existing `results/runs/<run>` copy unless `--force`.
- README §7.0: replaced the "noisy selection" hypothesis with the observed
  pattern in the val curves (CNN val IoU drifts down / oscillates after
  epoch 1-2 on a fixed val set; SegFormer stable).

### Fixed (review round 3)
- **Holdout leakage guard.** City roles are now enforced in code
  (`TRAIN_CITIES` / `VAL_CITY` / `HOLDOUT_CITIES`, `check_city_roles`,
  `verify_pretiled_cities` in `src/data.py`; `train_cities` /
  `holdout_cities` in every config). Previously train = "every city except
  Kitsap", so a fresh clone that only *copied* Vienna/Tyrol-W into
  `test_holdout/` would have trained on them. 5 tests added.
- Removed UTF-8 BOMs and CRLF line endings (`run.sh` could not execute on
  Linux/macOS); added `.gitattributes`.
- README: fixed the Citation block rendering, hedged untested mechanisms
  (ensemble, TTA), corrected "range 6–11 pt" to "6–11×", corrected the
  "everything else identical" claim, added the checkpoint-selection caveat
  (best_epoch 1–2 in three CNN runs) and `results/runs/` pointers.
- Added `scripts/collect_run_summaries.py` and `scripts/plot_val_curves.py`.
- Removed `results/metrics.csv.bak`; test count is now 79 (see below).

### Fixed (post-review)
- **Latency numbers in §7.1** now come from a single dedicated benchmark
  (`src/benchmark_latency.py`; 10 warmup + 50 timed iterations, per-iter
  `torch.cuda.synchronize()`, median reported). Earlier numbers were from
  an exploratory run and are not reproducible.

- **SAM ViT-B compute stats** (93.7 M params, 357.6 MB, 2767.7 MB encoder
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
