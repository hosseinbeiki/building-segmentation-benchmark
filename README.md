# building-segmentation-benchmark

A reproducible benchmark comparing **CNN** (U-Net, U-Net++), a **Transformer**
(SegFormer-B2), and their ensemble for building extraction from high-resolution
aerial imagery, with statistically-grounded evaluation and explicit reporting
of negative results.

> **TL;DR** SegFormer-B2 clearly outperforms both CNN baselines on the
> cross-city holdout (seed 42, per-image IoU: +0.129 to +0.136, paired
> bootstrap 95% CI excludes 0; the 3-seed means agree). Uniform 3-model
> ensembling lowers IoU (-4.3 pt, -6.0% relative); 3-way flip TTA raises it
> slightly (+1.5 pt, +2.1% relative, single seed, no CI). Both directions
> reported.

> **Navigation.** [TECHNICAL_SUMMARY.md](docs/TECHNICAL_SUMMARY.md) (1-page overview) |
> [DETAILED_RESULTS.md](docs/DETAILED_RESULTS.md) (deep dive) |
> [split.md](docs/split.md) (exact filenames)

---

## Evaluation conventions

> **Two IoU variants — used for different purposes.**
> - **Per-tile IoU** (mean over 10,368 tiles, one score per 512×512 tile,
>   empty-GT + empty-prediction tiles score 1.0): appears in the §7.1, §7.2 and
>   §7.4 tables. It is **not** the Inria-standard global pixel IoU, and
>   overlapping tile borders are scored twice, so these numbers are not
>   comparable to published Inria results.
> - **Per-image IoU** (aggregate tp/fp/fn per source image, then mean over
>   72 images): the unit of *statistical sampling*; used for every
>   significance claim, ablation comparison, and paired bootstrap
>   (§7.3, §8) so that resampling is done over independent image units,
>   not the 64-px-overlapping tiles.
> Both put SegFormer first by a wide margin. The order of the two CNNs is
> *not* stable: it changes between metrics and seeds (§7.2 vs §7.3, §7.4).
>
> **Validation is not test.** Kitsap (val, 36 images) was used for
> checkpoint selection (early stopping and best-checkpoint pick), so val
> numbers are *upward-biased* — the reported checkpoint is the one that did
> best on a 12-image subset of this val. **Holdout (Vienna + Tyrol-W, 72
> images) is the true out-of-sample test**, and is the reference for every
> headline claim below.
>
> **Ablations.** Section 7.3 (bootstrap) and the two ablations in §8 use
> *per-image* IoU for internal consistency — every baseline is recomputed
> with the same function, so deltas are directly comparable.

---

## 1. Key Findings

1. **SegFormer-B2 is the strongest model** on the truly out-of-sample
   cross-city holdout (Vienna + Tyrol-W, 72 images, 10,368 tiles):
   - Holdout IoU (per-tile, 3-seed mean): **0.721 ± 0.003**
     vs 0.614 ± 0.029 (U-Net) / 0.629 ± 0.018 (U-Net++)
   - Holdout IoU (per-image, seed=42, ablation baseline): **0.714**
     vs 0.578 (U-Net) / 0.585 (U-Net++)
   - Paired bootstrap 95% CI on holdout (per-image):
     SegFormer - U-Net = **+0.136 [+0.111, +0.164]**;
     SegFormer - U-Net++ = **+0.129 [+0.114, +0.145]** (seed-42 checkpoints) —
     both intervals exclude 0
   - Val (Kitsap, used for model selection): 0.685 ± 0.011 (3 seeds); this
     is upward-biased and not the reference number

2. **U-Net's generalization gap is largest, but this is a single-seed observation.**
   On seed=42 with 5 images per in-sample city, U-Net's gap (in-sample minus
   holdout) is +0.120; SegFormer's is +0.066; U-Net++'s is +0.069. Caveat:
   this is one seed and only 5 images per city. SegFormer and U-Net++ differ
   by ~0.003 — within noise. We keep the observation as a *hint*, not a claim.

3. **SegFormer's advantage is *not* uniform across building sizes**
   (Kitsap val, seed 42 — selection-biased; not re-run on the holdout). It dominates
   on medium buildings (0.596 vs 0.496 U-Net), ties on large buildings
   (0.655 vs 0.654 U-Net, but U-Net++ wins at 0.697), and **loses to U-Net on
   small buildings** (0.223 vs 0.248). More nuanced than "transformers are better".

4. **Uniform 3-model ensembling hurts** — holdout per-image IoU drops from
   **0.714** (SegFormer alone) to **0.671** (uniform ensemble), a **−6.0%**
   relative drop. A plausible but **untested** explanation is that averaging
   the dominant model's confident probabilities with those of two models that
   are ~0.13 IoU weaker pulls borderline pixels below the 0.5 threshold; a
   weighted or CNN-only ensemble (not run) would test this.

5. **3-way flip TTA *helps* SegFormer** — holdout per-image IoU rises from
   **0.714** (identity) to **0.729** (3-way flip average), a **+2.1%** gain.
   On val (Kitsap), the gain is +1.3%. This is a small, single-seed
   difference measured without a confidence interval (72 images); it should
   be read as "TTA did not hurt and may help slightly", not as an established
   gain. The mechanism (e.g. reduced boundary noise) was not investigated.

6. **SegFormer's boundary-distance errors (HD95) are much smaller.** On the
   holdout (seed 42), SegFormer's HD95 is 71.2 px vs 118.8 px for U-Net (40%
   lower), a larger relative gap than its per-tile IoU gain (+15.6%). HD95 is
   sensitive to a few badly wrong tiles, so it separates the models more than
   IoU does. The worst-5 tiles inspected on Kitsap val are complete misses
   (IoU about 0.02); since those tiles are selected for low IoU, this alone
   does not show that failures are generally all-or-nothing (only 19–33% of
   tiles reach IoU >= 0.7, see §10).

7. **Per-tile IoU is higher on the holdout than on Kitsap val for SegFormer**
   (0.721 vs 0.685, 3-seed means); for the CNNs the two differ by about as much
   as the seed-to-seed spread, in either direction (§7.4). Because val is
   selection-biased and the per-tile score depends on each city's share of
   empty tiles, we do not conclude that one domain is intrinsically harder.

8. **Zero-shot SAM did not match trained models in this configuration.**
   SAM ViT-B reaches IoU 0.168 ± 0.189 on 100 holdout tiles; on the *same
   100 tiles*, SegFormer-B2 reaches 0.758 ± 0.212. The comparison is a
   class-agnostic lower bound (AMG without prompts or classifier) rather
   than a tuned SAM baseline. Fine-tuning is the natural next step
   (see §7.5 and `IDEAS.md`).

9. **SegFormer's holdout IoU varies less across seeds than the CNNs'.** Across 3 seeds, SegFormer's holdout IoU spans
   **[0.719, 0.724]** (range 0.005); U-Net's spans **[0.581, 0.638]**
   (range 0.057). The CNN min–max ranges (0.035 for U-Net++, 0.057 for U-Net)
   are roughly 6–11× SegFormer's. A single-seed CNN run carries up to
   ±3 pt uncertainty on cross-city generalization, enough to flip a "better
   than" conclusion (Caveat: 3 seeds is a small sample; treat as
   indicative rather than precise. Part of the CNN spread may come from the
   checkpoint-selection protocol rather than the architecture — see §7.0.)

> Point 4 (ensembling) is a negative result; Point 5 (TTA) is a positive one.
> Both are reported with the same prominence.

---

## 2. Motivation

Building footprint extraction is a canonical dense-prediction task. Architecture
families (CNN / Transformer / foundation models) each have strong published
claims, but head-to-head evaluations under identical data, protocol, and metrics
are rare. This repository provides such a comparison — with statistical
significance, per-city generalization, per-size breakdowns, and negative
results alongside the headline numbers.

---

## 3. Datasets

Primary: **Inria Aerial Image Labeling** (<https://project.inria.fr/aerialimagelabeling/>).

| Split | Cities | Images | Purpose |
|---|---|---|---|
| Train | Austin, Chicago | 71 | Model fitting |
| Validation | Kitsap | 36 | Early stopping / checkpoint selection (12 of the 36 images are used during training) |
| Holdout test | Vienna, Tyrol-W | 72 | Final held-out evaluation |

Tiling: inference at 512x512 with 64-pixel overlap. Training uses pre-tiled
512x512 PNGs for speed (`src/prepare_tiles.py`).

**Note:** Inria's official test GT is held for the challenge; we therefore use
Vienna + Tyrol-W as a genuine cross-city holdout — the models never saw either
city during training or validation.

Exact image lists for all three splits are in [`docs/split.md`](docs/split.md)
and machine-readable in [`docs/splits/`](docs/splits/) (`train.txt`, `val.txt`,
`test_holdout.txt`, `split.json`). The data were obtained from the
Hugging Face mirror `blanchon/INRIA-Aerial-Image-Labeling`, not from the
official Inria site. One training image, `austin4.tif`, was **excluded**: three
download attempts stopped at about 40 MB of roughly 71 MB (the downloader,
`aria2c`, gave up at 57%), and we chose to drop it rather than train on a
truncated file. This reduces train from 72 to 71 images (<1.4%); details in
`docs/split.md`.

---

## 4. Models

| # | Model | Params (M) | Size (MB) | FLOPs (G) | Peak GPU Mem (MB) | Library |
|---|---|---|---|---|---|---|
| 1 | **U-Net** (ResNet-34) | 24.4 | 93.2 | 31.3 | 193 | segmentation-models-pytorch 0.4.0 |
| 2 | **U-Net++** (ResNet-34) | 26.1 | 99.5 | 73.7 | 457 | segmentation-models-pytorch 0.4.0 |
| 3 | **SegFormer-B2** (MiT-B2) | 24.7 | 94.3 | 25.2 | 292 | segmentation-models-pytorch 0.4.0 |
| 4 | **SAM ViT-B (zero-shot)** | 93.7 | 357.6 | n/a† | 2767.7† | `segment-anything` 1.0 |

Rows 1-3 use ImageNet-pretrained encoders. Row 4 (SAM) is frozen, zero-shot.

> **SAM (row 4) is zero-shot, no fine-tuning.** Evaluated on 100 random
> holdout tiles (seed=42) with `SamAutomaticMaskGenerator` + heuristic
> post-filtering (area in [200, 50000] px, aspect ratio in [0.2, 5]).
> Result: IoU = 0.168 ± 0.189 on those tiles; on the **same 100 tiles**,
> SegFormer-B2 reaches 0.758 ± 0.212 (see §7.5). Numbers for row 4 are
> measured by `src/measure_sam_and_compare.py` and stored in
> `results/compute.json`. `†` FLOPs cannot be traced by `fvcore` for
> SAM's attention ops; peak memory is the image encoder only
> (1024x1024, single forward), not full AMG.

> **FLOPs caveat.** `fvcore` does not count attention operations (`softmax`,
> multiplicative gating), pooling, or several elementwise operators. This
> systematically **underestimates SegFormer-B2**, whose transformer blocks are
> dominated by attention: the reported 25.2 G is a *lower bound*. U-Net and
> U-Net++ are mostly convolutional, so their counts (31.3 G, 73.7 G) are close
> to accurate. All three fit comfortably in 6 GB of VRAM.

U-Net++ uses ~2.3× U-Net's FLOPs for +1.5 pt val IoU (seed 42; +1.6 pt
holdout IoU over 3 seeds, within seed noise). But **FLOPs ≠ latency**: on our
RTX 3060 (batch=1, 512×512, AMP off), U-Net takes 14.2 ms/tile, U-Net++
36.7 ms and SegFormer-B2 31.7 ms (§7.1,
`results/extended/latency_benchmark.json`). SegFormer has the lowest counted
FLOPs (a lower bound) but is ~2.2× slower than U-Net, and gives the highest
IoU. No model dominates on all axes.

**SAM ViT-B** is evaluated zero-shot. The `segment-geospatial` wrapper
could not be installed on Windows (GDAL/rasterio conflicts), so we used
the `segment-anything` package with the ViT-B checkpoint directly.
See §7.5 and `IDEAS.md`.

---

## 5. Training Protocol

| Setting | Value |
|---|---|
| Loss | BCE + Dice (0.5 / 0.5) |
| Optimizer | AdamW, lr = 1e-4 (CNN) / 5e-5 (SegFormer) |
| Weight decay | 1e-4 |
| Scheduler | Linear warmup (1 epoch CNN / 3 epochs SegFormer) + cosine decay over the 50-epoch cap |
| Max epochs | 50 (ceiling; all runs stopped earlier via early stopping) |
| Batch size | 4 (CNN) / 2 (SegFormer), 6 GB VRAM constraint |
| Grad accumulation | 2 (CNN) / 4 (SegFormer) |
| Seed | 42 (also 123 and 2024, §7.4) |
| Mixed precision | AMP (torch.amp) |
| Augmentation | hflip + vflip + rotate90 (p=0.5) + mild color jitter |

**All nine training runs stopped by early stopping**, not by hitting
the 50-epoch ceiling. Actual `epochs_run` and `best_epoch` per model/seed are
tabulated in §7.0. The "max 50" in each config is a safety ceiling, not a
tuned parameter — the active stopping rule is
`EarlyStopping(monitor="val_iou", patience=10..12, mode="max")`.
See `results/runs/<model>/summary.json` for per-run values.

Because runs stop after 11–28 epochs, the cosine schedule (planned over 50
epochs) barely decays: the learning rate is still 9.0e-5 at epoch 11 of a
CNN run. Training is therefore effectively at a near-constant LR; a lower or
faster-decaying LR was not tried (see §7.0).

Hardware: single RTX 3060 Laptop (6 GB).

---

## 6. Metrics

- **IoU** — primary (per-tile mean)
- **Dice / F1** — harmonic mean
- **Boundary IoU** — IoU within a 5-pixel band around boundaries (after Cheng et al., CVPR 2021; erosion-based approximation, see `src/metrics.py`)
- **HD95** — 95th percentile of bidirectional boundary distances (px).
  Convention: both empty = 0; one empty = tile diagonal (724 px).
- **Precision / Recall**
- **Inference latency** — pure forward-pass, median over 50 timed runs
  (batch 1, 512×512, AMP off), see `src/benchmark_latency.py`
- **Model size** — MB of FP32 weights

Conventions: tiles with neither GT nor predicted buildings count as IoU = 1.0
(a tile with predictions but no GT scores 0). Val = 5,184 tiles (36 Kitsap
images); holdout = 10,368 tiles (72 images); 144 overlapping tiles per
5000×5000 image, each scored independently (no full-image stitching).

---

## 7. Main Results

### 7.0 Training runs (actual epochs, not caps)

The `epochs: 50` in each config is a ceiling. In practice every run stopped
via early stopping (patience 10 for CNNs, 12 for SegFormer-B2) — none reached
the cap. The table records what was actually run, per model and seed, as
reported in `results/runs/<model>/summary.json`.

| Model | seed | cap | epochs_run | best_epoch |
|---|---|---|---|---|
| U-Net (R34) | 42 | 50 | 21 | 11 |
| U-Net (R34) | 123 | 50 | 19 | 9 |
| U-Net (R34) | 2024 | 50 | 11 | 1 |
| U-Net++ (R34) | 42 | 50 | 12 | 2 |
| U-Net++ (R34) | 123 | 50 | 11 | 1 |
| U-Net++ (R34) | 2024 | 50 | 19 | 9 |
| SegFormer-B2 | 42 | 50 | 28 | 16 |
| SegFormer-B2 | 123 | 50 | 17 | 5 |
| SegFormer-B2 | 2024 | 50 | 23 | 11 |

No run reached the cap, so the configured ceiling (50, identical in all
configs) does not affect the results. Readers who want to verify may inspect
`results/runs/<model>/metrics.csv` (one row per completed epoch) and
`results/runs/<model>/summary.json` (final `epochs_run` and `best_epoch`);
`scripts/collect_run_summaries.py` copies them there from the (gitignored)
`logs/` directory, and `scripts/plot_val_curves.py` draws the val curves.

![Validation IoU per epoch for all nine runs](docs/figures/val_curves.png)

**Validation curves (`docs/figures/val_curves.png`).** On the fixed
12-image Kitsap validation set, the CNNs' val IoU is highest in the first
1–2 epochs of three runs (`best_epoch` = 1, 2, 1) and afterwards drifts down
and oscillates between roughly 0.37 and 0.55 while the training loss keeps
falling. SegFormer's val IoU stays in a 0.55–0.65 band. Because the val
images are the same at every epoch, this is epoch-to-epoch instability of the
CNN predictions on an unseen city (consistent with overfitting to Austin /
Chicago), not sampling noise of the validation images. Consequences: (i) the
CNN checkpoints that enter the comparison are early, arbitrary-looking
picks (`best_epoch` 1–11), so part of the CNN seed-to-seed spread in §7.4 may
come from *which* epoch was selected; (ii) selecting on all 36 val images
would not by itself remove this. Untested remedies: lower learning rate,
weight averaging (EMA/SWA), stronger colour augmentation, or averaging the
last k epochs. This is an observation plus hypotheses, not a tested result.

**Reproducibility check.** `unet_seed2024` was trained twice from scratch with
the same config. The second run reproduced the first exactly: same early-stop epoch (11), same best epoch (1), same val IoU
(0.5823 on the 12 training-time val images) and the same evaluation numbers
(val 0.6248, holdout 0.5808). This is one run on one machine (same GPU and
library versions), so it shows run-to-run determinism there, not
cross-hardware reproducibility. The per-model evaluation of the extra seeds is
in `results/extended/cnn_multiseed_eval.json`.

---

### 7.1 Validation (Kitsap — used for model selection, 5,184 tiles, seed 42)

| Model | IoU | Dice | Boundary IoU | HD95 (px) | Precision | Recall | ms/tile |
|---|---|---|---|---|---|---|---|
| U-Net | 0.6043 | 0.6947 | 0.4011 | 122.66 | 0.8297 | 0.6823 | 14.16 |
| U-Net++ | 0.6191 | 0.7108 | 0.4036 | 114.70 | 0.8522 | 0.6878 | 36.73 |
| **SegFormer-B2** | **0.6878** | **0.7774** | **0.4208** | **72.81** | 0.8515 | **0.7713** | 31.69 |

> **Latency** is pure forward-pass (batch=1, 512×512, AMP off,
> 10 warmup + 50 timed iterations, `torch.cuda.synchronize()` per iter,
> median reported) measured by `python -m src.benchmark_latency`.
> Full distribution (mean/std/p95/min/max) in
> `results/extended/latency_benchmark.json`. These are compute-only
> numbers; `results/metrics.csv` includes HD95 overhead per tile and
> is therefore higher (~25-30 ms for U-Net, ~14-17 ms for U-Net++,
> ~14-19 ms for SegFormer).

### 7.2 Cross-city Holdout (Vienna + Tyrol-W, 10,368 tiles, seed 42)

| Model | IoU | Dice | Boundary IoU | HD95 (px) | Precision | Recall |
|---|---|---|---|---|---|---|
| U-Net | 0.6218 | 0.7135 | 0.3375 | 118.79 | 0.8031 | 0.7431 |
| U-Net++ | 0.6138 | 0.7085 | 0.3431 | 116.44 | 0.8369 | 0.7058 |
| **SegFormer-B2** | **0.7186** | **0.8044** | **0.3753** | **71.22** | **0.8407** | **0.8295** |

### 7.3 Statistical significance (paired bootstrap on holdout)

Per-image IoU of the seed-42 checkpoints, 72 Vienna + Tyrol-W images, **paired** bootstrap (same
resampling index vector for both models per iteration), 1000 resamples,
α = 0.05.

| Comparison | Δ IoU (holdout) | 95% CI | Significant? |
|---|---|---|---|
| SegFormer − U-Net | **+0.136** | [+0.111, +0.164] | **Yes** |
| SegFormer − U-Net++ | **+0.129** | [+0.114, +0.145] | **Yes** |

Both CIs exclude zero by a wide margin. Since the sampling units are
individual images (not tiles), the CI reflects *image-to-image* variability,
which is the relevant source of noise for a cross-city claim. The
non-paired variant (which ignores the matched-pairs structure) would give a
slightly wider, more conservative CI; the paired variant is standard for
comparing two models on the same inputs. Caveat: the resampling treats the
72 images as exchangeable, but they come from only two cities, so the interval
does not capture city-to-city variability; "cross-city" here means two unseen
cities.

---

### 7.4 Multi-seed validation

Every model was retrained with three independent random seeds (42, 123, 2024),
keeping data, hyperparameters, and the validation subset fixed.

**IoU mean ± std (3 seeds):**

| Model | Val (36 img) | Holdout (72 img) | CV (holdout) |
|---|---|---|---|
| U-Net | 0.6227 ± 0.0175 | 0.6135 ± 0.0294 | 4.79% |
| U-Net++ | 0.6168 ± 0.0167 | 0.6293 ± 0.0177 | 2.81% |
| **SegFormer-B2** | **0.6853 ± 0.0106** | **0.7212 ± 0.0027** | **0.37%** |

The per-seed numbers come from `python -m src.eval_multiseed`; mean, std and
CV (std / mean) from `python scripts/aggregate_multiseed.py`
(`results/extended/multiseed_summary.json`).

**Per-seed holdout IoU:**

| Seed | U-Net | U-Net++ | SegFormer |
|---|---|---|---|
| 42 | 0.6218 | 0.6138 | 0.7186 |
| 123 | 0.6378 | 0.6255 | 0.7239 |
| 2024 | 0.5808 | 0.6486 | 0.7210 |
| **Mean ± std** | 0.6135 ± 0.0294 | 0.6293 ± 0.0177 | **0.7212 ± 0.0027** |

**Key observations:**

1. **SegFormer's advantage is seed-robust**: even its lowest holdout seed
   (0.7186) is >7 pt above the best CNN seed (0.6486). Its holdout std (0.003)
   comes from a min–max range roughly 6–11× narrower than the CNNs' — caveat: 3
   seeds only.
2. **CNN seed sensitivity is non-trivial**: U-Net's holdout IoU varies by
   about ±3 pt (1 SD; CV 4.8%) across seeds — enough to change its relation to
   U-Net++ from slightly better (seed 123: +1.2 pt) to clearly worse (seed 2024:
   -6.8 pt). **Single-seed CNN comparisons carry about ±3 pt uncertainty on
   holdout.**
3. **The two CNNs are not distinguishable with 3 seeds** (holdout 0.629 ± 0.018
   vs 0.614 ± 0.029; val 0.617 ± 0.017 vs 0.623 ± 0.018): the order flips
   between val and holdout, which says more about noise than about
   generalization.
4. **The val↔holdout relation is unstable across seeds** for U-Net: seed=123:
   val ≈ holdout (0.639 vs 0.638); seed=2024: val > holdout (0.625 vs 0.581).
   Kitsap val is a noisy proxy at the single-seed level.

---

### 7.5 Zero-shot SAM

To complete the intended 3-way comparison (CNN vs Transformer vs Foundation
Model), we evaluated **SAM ViT-B** (93.7M params) in **zero-shot mode** on
**100 random holdout tiles** (seed=42). No fine-tuning, no prompts — just
the automatic mask generator with heuristic post-filtering (area in
[200, 50000] px, aspect ratio in [0.2, 5]).

SegFormer-B2 was **re-evaluated on the identical 100 tiles** so that the
two IoU numbers are directly comparable. U-Net and U-Net++ are omitted
from this table for brevity; their full-holdout numbers appear in §7.2.

| Model | IoU (same 100 tiles) | Dice | Boundary IoU | HD95 (px) |
|---|---|---|---|---|
| **SAM ViT-B (zero-shot)** | **0.168 ± 0.189** | 0.249 | 0.086 | 317.5 |
| SegFormer-B2 (trained, seed=42, same 100 tiles) | **0.758 ± 0.212** | — | — | — |

**Key observations:**

1. **SAM is ~4.5x worse than SegFormer** on the same 100 tiles
   (0.168 vs 0.758 IoU). This is a clear negative result in this
   configuration: zero-shot foundation models are **not competitive** for
   building extraction in this configuration (class-agnostic automatic mask
   generation, no prompts or classifier).

2. **Extreme per-tile instability** (std=0.189, larger than the mean of 0.168):
   some tiles reach IoU 0.47, others exactly 0.00. SAM segments *everything* -- trees,
   roads, cars, shadows, facades. It is a class-agnostic instance segmenter,
   not a semantic segmenter.

3. **The gap is large relative to sampling noise.** On 100 tiles, a normal-approximation
   95% CI for SAM's IoU (mean ± 1.96·se with se = std/√n) is **[0.131, 0.205]** -- the upper bound
   is about 3.7x below SegFormer's 0.758 on the same tiles. Even SAM's best tile (0.47) is far
   below the mean of every trained model. Sampling variability cannot
   explain this gap.

4. **Why it fails.** SAM was trained on *generic object segmentation*
   (SA-1B: 1.1B masks over diverse natural images) with **no semantic
   labels**. It has no concept of "building vs tree". Fine-tuning -- a
   lightweight decoder on the frozen encoder -- is the natural next step.

**Config used:** `points_per_side=32`, `pred_iou_thresh=0.80`,
`stability_score_thresh=0.90`, `min_mask_region_area=100`. Full per-tile
results in `results/extended/sam_zeroshot.json`.

---

## 8. Ablations

Two experiments built on the seed-42 SegFormer-B2 (per-image IoU on holdout, 72 images; single seed, no confidence intervals):

1. **Uniform 3-model ensembling hurts (mildly).** IoU drops from **0.714**
   (SegFormer alone) to **0.671** (uniform average of U-Net + U-Net++ +
   SegFormer sigmoids), a **-6.0%** relative drop. A plausible
   but **untested** explanation: averaging with two much weaker models pulls
   borderline pixels below the 0.5 threshold (weighted / CNN-only ensembles
   were not run).

2. **3-way flip TTA helps (mildly).** IoU rises from **0.714** (identity)
   to **0.729** (average of identity, h-flip, v-flip), a **+2.1%** gain.
   On val, the gain is +1.3%. Single seed, no CI on this difference.

**Take-away.** Neither ablation changes the ranking: SegFormer's individual
prediction (IoU 0.714) beats the 3-model ensemble (IoU 0.671), and 3-way TTA
is a small add-on (IoU 0.729) rather than a substitute for the model.

Full analysis: [DETAILED_RESULTS.md](docs/DETAILED_RESULTS.md).

---

## 9. Visual Comparison

Three held-out cross-city examples (Vienna, Tyrol-W). Generated by
`python -m src.make_figures`.

**Example 1 — Vienna:**
![Vienna 1](docs/figures/comparison_holdout_01.png)

**Example 2 — Tyrol-W:**
![Tyrol-W 2](docs/figures/comparison_holdout_02.png)

**Example 3 — Vienna:**
![Vienna 3](docs/figures/comparison_holdout_03.png)

---

## 10. Error Analysis

Three recurring failure modes across all three models:

- **False positives on bright non-building surfaces** (airport tarmac, light terrain, parking lots).
- **False positives on small vehicles** (cars, trucks on roads).
- **False negatives on adjacent buildings** (rowhouses sharing walls; the model detects one and misses the other).

The worst-5 tiles per model are complete misses (IoU about 0.02). They are selected for low IoU, so they illustrate the failure modes rather than their frequency: only 19% (U-Net), 19% (U-Net++) and 33% (SegFormer) of tiles with buildings reach IoU >= 0.7, i.e. most tiles are partially segmented.

SegFormer's worst-5 tiles on Kitsap validation:

![SegFormer failures](docs/figures/r6_failures_segformer.png)

Six-category quantitative breakdown over the 3,695 Kitsap val tiles that contain buildings (seed 42): compared with U-Net, SegFormer almost halves
FN-dominant tiles (55% -> 33%) but doubles boundary-error tiles (7% -> 16%).

Full table and per-tile analysis in [DETAILED_RESULTS.md §2](docs/DETAILED_RESULTS.md#2-quantitative-error-taxonomy-a4).

---

## 11. Reproducibility

### 11.1 Setup

```powershell
# Windows
.\run.ps1 setup
```
```bash
# Linux / macOS
./run.sh setup
```

### 11.2 Dry-run (no dataset needed)

```powershell
.\run.ps1 train-dry
.\run.ps1 eval-dry
.\run.ps1 viz-dry
```

### 11.3 Prepare the data

1. Download Inria Aerial Image Labeling (see `data/README.md`) and place the
   labelled tiles under `data/raw/inria/train/{images,gt}/`.
2. Build the holdout split (copies the 72 Vienna + Tyrol-W image+gt pairs into
   `data/raw/inria/test_holdout/{images,gt}/`; nothing is removed from `train/`):

   ```
   python scripts/prepare_holdout.py
   ```

3. Pre-tile the training images (Austin + Chicago only):

   ```
   python -m src.prepare_tiles
   ```

City roles are enforced in code (`TRAIN_CITIES`, `VAL_CITY`, `HOLDOUT_CITIES`
in `src/data.py`, mirrored by `train_cities` / `holdout_cities` in every
config), not by the contents of `train/`. Vienna and Tyrol-W are excluded from
training, pre-tiling and validation even while their files remain in `train/`;
overlapping roles raise an error, and a stale `data/processed` tile set
containing a holdout city is rejected. Paths honor `cfg["data"]["root"]`, so
`DATA_DIR` in `.env` is respected.

### 11.4 Train (3 models x 3 seeds)

```
# seed=42 (default)
python -m src.train --config configs/unet.yaml
python -m src.train --config configs/unetpp.yaml
python -m src.train --config configs/segformer.yaml

# additional seeds for multi-seed analysis
python -m src.train --config configs/unet_seed123.yaml
python -m src.train --config configs/unet_seed2024.yaml
python -m src.train --config configs/unetpp_seed123.yaml
python -m src.train --config configs/unetpp_seed2024.yaml
python -m src.train --config configs/segformer_seed123.yaml
python -m src.train --config configs/segformer_seed2024.yaml
```

Every run stops by early stopping (patience 10 for CNNs, 12 for
SegFormer). `train` refuses to start if a completed run with the same
`model.name` already exists (it would otherwise resume it and overwrite
`best.pt` and the logs); give new experiments a new `model.name`. Actual per-run `epochs_run` and `best_epoch` are in §7.0.

### 11.5 Evaluate (val + holdout)

```
# All nine checkpoints (3 models x 3 seeds), val + holdout; saves after each model
# and skips models already evaluated, so an interrupted run can be restarted
python -m src.eval_multiseed

# Mean / std / CV tables for §7.4 -> results/extended/multiseed_summary.json|csv
python scripts/aggregate_multiseed.py

# One checkpoint at a time
python -m src.evaluate --checkpoint checkpoints/unet/best.pt --split val
python -m src.evaluate --checkpoint checkpoints/unet/best.pt --split holdout
# add --no-persist to print metrics without appending to results/metrics.csv|json
```

### 11.6 Extended analyses (R1-R7)

```
# val
python -m src.extended_eval --only r1,r2,r3,r7 --split val
python -m src.extended_eval --only r4 --models segformer --split val
python -m src.extended_eval --only r5 --split val

# holdout (the reference numbers in §7.3 and §8)
python -m src.extended_eval --only r3 --split holdout
python -m src.extended_eval --only r4 --models segformer --split holdout
python -m src.extended_eval --only r5 --split holdout
```

### 11.7 SAM, latency, FLOPs

```
# SAM ViT-B zero-shot + SegFormer on the same 100 holdout tiles
python -m src.measure_sam_and_compare

# Forward-pass latency (batch=1, 512x512, AMP off)
python -m src.benchmark_latency

# FLOPs + peak memory (fvcore)
python -m src.measure_flops
```

### 11.8 Figures + tests

```
python -m src.make_figures
python -m src.error_analysis
python -m pytest tests/ -v
```

### Hardware

All results on a single NVIDIA RTX 3060 Laptop (6 GB VRAM).

| Item | Time |
|---|---|
| U-Net training | ~1.5 h per seed x 3 seeds |
| U-Net++ training | ~2 h per seed x 3 seeds |
| SegFormer-B2 training | ~3.5 h per seed x 3 seeds |
| **Total (9 train runs)** | **~21 GPU-hours** |
| Extended eval (R1-R7) | ~1 h |
| SAM 100-tile | ~7 min |
| Latency benchmark | <1 min |

## 12. Repository Structure

```
building-segmentation-benchmark/
|-- README.md, CHANGELOG.md, LICENSE, IDEAS.md
|-- requirements.txt, check_env.py, run.ps1, run.sh, .gitattributes
|-- configs/               # YAML per model and seed
|-- src/
|   |-- config.py                    # YAML + .env loader
|   |-- data.py                      # dataset, tiling, city roles, dataloaders
|   |-- prepare_tiles.py             # pre-tile raw .tif -> 512 PNG
|   |-- models.py                    # model factory
|   |-- losses.py                    # BCE + Dice
|   |-- metrics.py                   # IoU / Dice / BoundaryIoU / P / R / HD95
|   |-- train.py                     # training loop (resume-safe)
|   |-- evaluate.py                  # checkpoint evaluation (val / test / holdout)
|   |-- eval_multiseed.py            # all-seed evaluation (resumable)
|   |-- extended_eval.py             # R1-R7 extended analyses
|   |-- error_analysis.py            # A4 error taxonomy
|   |-- visualize.py, make_figures.py
|   |-- measure_flops.py, benchmark_latency.py
|   |-- measure_sam_and_compare.py, sam_zeroshot.py
|-- scripts/               # prepare_holdout, aggregate_multiseed, collect_run_summaries, plot_val_curves
|-- tests/                 # 79 pytest tests (incl. split-leakage guards)
|-- docs/                  # TECHNICAL_SUMMARY, DETAILED_RESULTS, split.md, splits/, figures/
|-- results/               # tracked: metrics.csv/json, extended/, runs/
|-- data/README.md         # data layout and download steps (data/ itself is gitignored)
|-- checkpoints/, logs/    # gitignored
```

---

## 13. Limitations

- **SAM is zero-shot only.** `segment-geospatial` could not be installed on
  Windows (GDAL/rasterio); we used the simpler `segment-anything` package with
  the ViT-B checkpoint instead. Full fine-tuning (LoRA or decoder) is not
  attempted — this would be a separate project (see `IDEAS.md`). Zero-shot SAM
  reached 0.168 IoU (§7.5); because this baseline is deliberately weak
  (see below), it is consistent with, but does not establish, that in-domain
  training is necessary.
  The reported IoU is a **class-agnostic lower bound**: AMG
  produces masks for all objects (trees, cars, shadow edges) and our
  post-filter keeps a heuristic building-like subset. A tuned baseline
  (prompts from GT bounding boxes, or a lightweight classifier on
  top) would raise the SAM number and is left as future work.
- **Single GPU, three seeds** — all models were trained with 3 seeds (42, 123, 2024) on one RTX 3060. §7.4 reports multi-seed statistics; the tables in §7.1–7.3 and the analyses in §8–10 use the seed-42 models.
- **Two training cities, two holdout cities** — models are trained on Austin + Chicago only (not the usual five-city Inria training set), and "cross-city" generalization is measured on two unseen cities; image-level bootstrap intervals do not capture city-level variability.
- **Non-standard primary metric** — per-tile mean IoU with empty-tile = 1 and double-counted overlaps (§6); it is not the Inria-standard global pixel IoU, and predictions use a fixed 0.5 threshold without full-image stitching.
- **CNN val IoU on the unseen city is unstable across epochs** — best epochs of
  1–2 in three CNN runs and large oscillations afterwards (§7.0); the
  reported CNN checkpoints are therefore sensitive to which epoch is picked.
- **Small in-sample test (R1)** — 5 images per city (Austin, Chicago).
  Indicative, not definitive.
- **No multi-dataset comparison** — WHU Building (in `IDEAS.md`) not evaluated.
- **No hyperparameter search; settings are not identical across models** —
  the learning rate is 1e-4 for the CNNs and 5e-5 for SegFormer (a common
  convention for fine-tuning transformers, not tuned), the per-step batch /
  gradient accumulation is 4×2 vs 2×4 (effective batch 8 for all), warmup is
  1 vs 3 epochs and early-stopping patience 10 vs 12. Loss, optimizer and
  augmentation are identical. A different learning rate could shift the
  ranking; this is a default-settings comparison, not a SOTA chase.
- **Boundary IoU** — erosion-based approximation with a 5-pixel kernel
  (`src/metrics.py`). Finer metrics (trimap) not implemented.

---

## 14. Citation

If you use this benchmark, please cite the dataset, the model
architectures, and the libraries.

### Dataset

```bibtex
@inproceedings{maggiori2017inria,
  title     = {Can Semantic Labeling Methods Generalize to Any City?
               The {Inria} Aerial Image Labeling Benchmark},
  author    = {Maggiori, Emmanuel and Tarabalka, Yuliya and Charpiat, Guillaume
               and Alliez, Pierre},
  booktitle = {IEEE International Geoscience and Remote Sensing Symposium (IGARSS)},
  year      = {2017}
}
```

### Model architectures

```bibtex
@inproceedings{ronneberger2015unet,
  title     = {U-Net: Convolutional Networks for Biomedical Image Segmentation},
  author    = {Ronneberger, Olaf and Fischer, Philipp and Brox, Thomas},
  booktitle = {International Conference on Medical Image Computing and
               Computer-Assisted Intervention (MICCAI)},
  year      = {2015}
}

@inproceedings{zhou2018unetpp,
  title     = {{UNet++}: A Nested U-Net Architecture for Medical Image Segmentation},
  author    = {Zhou, Zongwei and Siddiquee, Md Mahfuzur Rahman and
               Tajbakhsh, Nima and Liang, Jianming},
  booktitle = {Deep Learning in Medical Image Analysis and Multimodal Learning
               for Clinical Decision Support (DLMIA)},
  year      = {2018}
}

@inproceedings{xie2021segformer,
  title     = {{SegFormer}: Simple and Efficient Design for Semantic Segmentation
               with Transformers},
  author    = {Xie, Enze and Wang, Wenhai and Yu, Zhiding and Anandkumar, Anima
               and Alvarez, Jose M. and Luo, Ping},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2021}
}

@inproceedings{kirillov2023sam,
  title     = {Segment Anything},
  author    = {Kirillov, Alexander and Mintun, Eric and Ravi, Nikhila and
               Mao, Hanzi and Rolland, Chloe and Gustafson, Laura and
               Xiao, Tete and Whitehead, Spencer and Berg, Alexander C. and
               Lo, Wan-Yen and Doll{\'a}r, Piotr and Girshick, Ross},
  booktitle = {IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2023}
}
```

### Metrics

```bibtex
@inproceedings{cheng2021boundaryiou,
  title     = {Boundary {IoU}: Improving Object-Centric Image Segmentation Evaluation},
  author    = {Cheng, Bowen and Girshick, Ross and Doll{\'a}r, Piotr and
               Berg, Alexander C. and Kirillov, Alexander},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2021}
}
```

### Libraries

```bibtex
@misc{smp_lib,
  title  = {Segmentation Models {PyTorch}},
  author = {Iakubovskii, Pavel},
  year   = {2019},
  url    = {https://github.com/qubvel/segmentation_models.pytorch}
}

@inproceedings{paszke2019pytorch,
  title     = {{PyTorch}: An Imperative Style, High-Performance Deep Learning Library},
  author    = {Paszke, Adam and Gross, Sam and Massa, Francisco and Lerer, Adam
               and Bradbury, James and Chanan, Gregory and Killeen, Trevor and
               Lin, Zeming and Gimelshein, Natalia and Antiga, Luca and others},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2019}
}

@misc{timm_lib,
  title  = {{PyTorch} Image Models ({timm})},
  author = {Wightman, Ross},
  year   = {2019},
  url    = {https://github.com/huggingface/pytorch-image-models}
}
```

## 15. License

MIT — see [LICENSE](LICENSE).

