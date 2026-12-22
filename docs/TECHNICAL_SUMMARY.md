# Technical Summary

A one-page overview of the benchmark. For full details, see `README.md` and
`docs/DETAILED_RESULTS.md`.

## TL;DR

A reproducible benchmark of three trainable segmentation architectures
(U-Net, U-Net++, SegFormer-B2) plus one zero-shot foundation model (SAM
ViT-B) for building extraction from aerial imagery. Emphasis on rigor:
paired bootstrap significance, multi-seed validation, per-size and
per-city breakdowns, error taxonomy, and negative results.

**Headline numbers** â€” cross-city holdout (Vienna + Tyrol-W, 72 images,
10,368 tiles, per-tile IoU, mean Â± std across 3 seeds 42/123/2024):

| Model | Holdout IoU | CV |
|---|---|---|
| U-Net (ResNet-34) | 0.614 Â± 0.029 | 4.8% |
| U-Net++ (ResNet-34) | 0.629 Â± 0.018 | 2.8% |
| **SegFormer-B2 (MiT-B2)** | **0.721 Â± 0.003** | 0.4% |
| SAM ViT-B (zero-shot) | 0.168 Â± 0.189 (n=100 tiles) | â€” (see Â§4 note) |

SegFormer-B2's advantage over both CNNs is statistically significant under
**paired bootstrap** on holdout (per-image IoU, N=72 images):

| Comparison | Î” IoU | 95% CI | Sig. |
|---|---|---|---|
| SegFormer âˆ’ U-Net | +0.136 | [+0.111, +0.164] | Yes |
| SegFormer âˆ’ U-Net++ | +0.129 | [+0.114, +0.145] | Yes |

## Data and splits

- Dataset: **Inria Aerial Image Labeling** (public, standard benchmark)
- **Train** (71 images): Austin + Chicago
- **Val** (36 images): Kitsap â€” used for **model selection only**
  (early stopping / best checkpoint). Val numbers are upward-biased and are
  not the reference for the headline claims.
- **Holdout** (72 images): Vienna + Tyrol-W â€” never seen during training or
  validation. **This is the true out-of-sample test.**

Exact filenames in `docs/split.md` and `docs/splits/`. One training image
(`austin4.tif`) was excluded because three download attempts from the Hugging
Face mirror stopped at about 40 of ~71 MB (see `docs/split.md`).

## Metric conventions

Two IoU variants are used and always reported explicitly:

- **Per-tile IoU** (mean over 10,368 tiles). Tile-level quality, with the convention
  that a tile with no GT building and no prediction scores 1.0. This is **not**
  the Inria-standard global pixel IoU, so values are not comparable to
  published Inria numbers. Used for primary model comparison here.
- **Per-image IoU** (aggregate tp/fp/fn per source image, then mean over 72).
  Avoids double-counting the 64-px tile overlap. Used for ablation studies
  (TTA, ensemble, paired bootstrap) so that every baseline and every
  variant is computed by the identical function.

An earlier draft mixed the two in ablation comparisons, which produced
spurious "TTA hurts âˆ’5.8%" and "ensemble hurts âˆ’13.7%" numbers. Both have
been corrected (see "Corrected ablations" below); the paired-bootstrap CIs
are computed on the same per-image scale.

## Novel findings

### 1. SegFormer's advantage is size-dependent (not uniform)

| Size bin | U-Net | U-Net++ | SegFormer |
|---|---|---|---|
| Small (< 500 pxÂ²) | 0.248 | 0.189 | 0.223 |
| Medium (500â€“5000) | 0.496 | 0.517 | **0.596** |
| Large (> 5000) | 0.654 | **0.697** | 0.655 |

SegFormer dominates on medium buildings (+10 pts over U-Net), ties on large,
and loses on small buildings to U-Net. The picture is more nuanced than
"transformers are better".

### 2. Different failure modes between families

Error taxonomy over 3,695 tiles with GT buildings:

| Category | U-Net | U-Net++ | SegFormer |
|---|---|---|---|
| Well segmented (IoU â‰¥ 0.7) | 19% | 19% | **33%** |
| FN-dominant | 55% | 58% | **33%** |
| Boundary error | 7% | 7% | **16%** |
| FP-dominant | 8% | 7% | 8% |

SegFormer almost halves FN-dominant failures (finds more buildings) but
doubles boundary errors â€” consistent with a coarser final-resolution head.

### 3. SegFormer's seed stability is much tighter than the CNNs' on holdout

Across 3 seeds, SegFormer's holdout IoU spans **[0.719, 0.724]** (range
0.005); U-Net's spans **[0.581, 0.638]** (range 0.057) â€” a 10Ã— wider range (3 seeds only; indicative).
A single-seed CNN run carries up to Â±3 pt uncertainty on cross-city
generalization. *(Caveat: 3 seeds is a small sample; treat as indicative,
not precise.)*

### 4. Corrected ablations (metric-consistent)

Both ablations are on SegFormer-B2 with **per-image IoU** for identity, TTA
and ensemble alike, N=72 images.

| Configuration | Holdout IoU | Î” vs identity |
|---|---|---|
| SegFormer alone (identity) | **0.714** | â€” |
| SegFormer + 3-way flip TTA | **0.729** | **+2.1%** |
| Uniform ensemble (U-Net + U-Net++ + SegFormer) | 0.671 | **âˆ’6.0%** |

- 3-way flip TTA *helps* mildly (+2.1%); the earlier "âˆ’5.8%" figure was an
  artifact of comparing TTA per-image IoU against a per-tile baseline.
- Uniform 3-model ensembling hurts mildly (âˆ’6.0%); the earlier "âˆ’13.7%"
  figure was the same artifact.
- Neither ablation changes the ranking: SegFormer alone (0.714) beats the
  3-model ensemble (0.671); TTA is a small add-on, not a substitute.

### 5. Compute efficiency

| Model | Params | FLOPs (fvcore) | Peak GPU Mem |
|---|---|---|---|
| U-Net | 24.4 M | 31.3 G | 193 MB |
| U-Net++ | 26.1 M | 73.7 G | 457 MB |
| SegFormer-B2 | 24.7 M | 25.2 G* | 292 MB |
| SAM ViT-B (encoder only, 1024x1024) | 93.7 M | n/a | 2767.7 MB |

U-Net++ uses ~2.3Ã— U-Net's FLOPs for +1.5 pt IoU â€” poor FLOPs efficiency.
But **FLOPs â‰  latency**: measured forward-pass latency on the same
RTX 3060 (batch=1, 512Ã—512, AMP off) is U-Net 14.2 ms, U-Net++ 36.7 ms,
SegFormer-B2 31.7 ms per tile. SegFormer trades ~2.2Ã— U-Net's latency
for the highest IoU; no model dominates on both compute and accuracy.
*fvcore undercounts attention ops, so the true SegFormer FLOPs are
higher than 25.2 G â€” though likely still below U-Net++.*

## What is limited or excluded

- **SAM (zero-shot)**: included as a **negative result** in this configuration.
  IoU = 0.168 Â± 0.189 on 100 holdout tiles; on the **same 100 tiles**,
  SegFormer-B2 reaches 0.758 Â± 0.212. The 95% bootstrap CI [0.131, 0.205]
  for SAM is far below SegFormer's point estimate. **Caveat:** the SAM
  number is a class-agnostic lower bound â€” `SamAutomaticMaskGenerator`
  emits masks for trees, cars, and shadow edges; our heuristic post-filter
  keeps a building-like subset without any prompt or classifier. A tuned
  baseline (prompts from GT boxes, or a lightweight classifier on top)
  would raise this number and is future work (`IDEAS.md`).
- **Multi-seed scope**: all three trainable models got 3 seeds; see Â§7.4 in
  README. SegFormer's holdout range (0.005) is roughly 6â€“11Ã— narrower than the
  CNNs' (0.035â€“0.057); the CNN spread may be partly caused by early-peaking
  checkpoint selection (README Â§7.0).
- **WHU Building cross-dataset test**: not evaluated (bandwidth).
- **No hyperparameter search**: intentional â€” protocol-controlled
  comparison, not SOTA chasing. LR is set per architecture at standard
  values; a small independent LR sweep per model would strengthen the
  claim that "SegFormer's advantage is architectural, not tuning luck".
- **SAM compute numbers (93.7M, 357.7 MB)**: from the official ViT-B
  checkpoint; not measured through the same fvcore/memory harness as the
  other three models.

## Reproducibility

- **80 pytest tests** (68 earlier + 12 added in the latest revisions: split-leakage, holdout loader, dry-run no-resume, multi-seed aggregation).
- **`run.ps1` / `run.sh`** wrappers for setup / train / eval / viz.
- **`python -m src.train --dry-run`**: 2-epoch smoke test on synthetic data
  (no dataset download required).
- **Pinned `requirements.txt`** â€” torch 2.5.1+cu121, smp 0.4.0, timm 0.9.7,
  transformers 4.44.2.
- **All metrics JSONs** in `results/` are regenerable from checkpoints.

## Where to look

- Full README: `README.md` (~19 KB, 15 sections)
- Detailed extended results (R1â€“R7, A4): `docs/DETAILED_RESULTS.md`
- Split details: `docs/split.md` + `docs/splits/`
- Figures: `docs/figures/` (8 PNGs)
- Code: `src/` (17 modules)
- Results: `results/` (metrics.csv, extended/*.json)
- Tests: `tests/` (80 tests)
