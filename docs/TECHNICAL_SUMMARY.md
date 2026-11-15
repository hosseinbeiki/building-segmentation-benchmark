# Review Brief

A one-page overview for external reviewers. Read this **before** diving into
the full `README.md`.

## TL;DR

This is a **reproducible benchmark** of three segmentation architectures
(U-Net, U-Net++, SegFormer-B2) for building extraction from aerial imagery.
The key contribution is not "which model wins" — it is **rigor**: statistical
significance testing, multi-seed validation, honest reporting of negative
results, and a fine-grained error taxonomy.

**Headline numbers** (Kitsap validation, 36 images, 5,184 tiles):

| Model | Val IoU (3 seeds) | Holdout IoU (3 seeds) |
|---|---|---|
| U-Net (R34) | 0.623 ± 0.018 | 0.614 ± 0.029 |
| U-Net++ (R34) | 0.617 ± 0.017 | 0.629 ± 0.018 |
| **SegFormer-B2** | **0.685 ± 0.011** | **0.721 ± 0.003** |
| SAM ViT-B (zero-shot) | — | 0.205 ± 0.252 (n=25 tiles) |

All values are mean ± std across 3 random seeds (42, 123, 2024), except SAM
(which has no training). Seed=42 values for backward compatibility with the
R1–R7 analyses: val IoU = 0.604 / 0.619 / 0.688; holdout = 0.622 / 0.614 / 0.719.

Cross-city holdout (Vienna + Tyrol-W, 72 images, 10,368 tiles):

| Model | IoU |
|---|---|
| U-Net | 0.622 |
| U-Net++ | 0.614 |
| **SegFormer-B2** | **0.721 ± 0.003** |

SegFormer's advantage is **statistically significant** (bootstrap 95% CI
excludes zero) and **seed-robust** (std < 1.6% of mean across 3 seeds).

## Data and splits

- Dataset: **Inria Aerial Image Labeling** (public, standard benchmark)
- **Train** (71 images): austin + chicago
- **Val** (36 images): kitsap (spatial out-of-sample)
- **Test holdout** (72 images): vienna + tyrol-w (never seen during training)

All splits documented with exact filenames in `docs/split.md` and
`docs/splits/`. One training image (`austin4.tif`) was excluded after 3 failed
download attempts (documented in `docs/split.md`).

## Novel / interesting findings

### 1. SegFormer's advantage is **size-dependent** (not uniform)

| Size bin | U-Net | U-Net++ | SegFormer |
|---|---|---|---|
| Small (< 500 px2) | **0.248** | 0.189 | 0.223 |
| Medium (500-5000) | 0.496 | 0.517 | **0.596** |
| Large (> 5000) | 0.654 | **0.697** | 0.655 |

- SegFormer dominates on **medium** buildings (+10 pts over U-Net).
- On **large** buildings, U-Net++ actually beats SegFormer.
- On **small** buildings, all models fail — U-Net is least bad.
- **More nuanced than "transformers are better".**

### 2. Negative results reported honestly

- **Uniform ensemble of 3 models HURTS**: IoU drops **-13.7%**
  (0.688 → 0.594). When one model dominates, uniform averaging dilutes
  its confident predictions.
- **3-way flip TTA HURTS SegFormer**: **-5.8%** IoU. The model is already
  approximately flip-invariant due to training augmentation.
- These are reported prominently, not buried. **Most ML benchmarks only
  report positive results.**

### 3. Different failure modes between families

Error taxonomy over 3,695 tiles with GT buildings:

| Category | U-Net | U-Net++ | SegFormer |
|---|---|---|---|
| Well segmented (IoU >= 0.7) | 19% | 19% | **33%** |
| FN-dominant | 55% | 58% | **33%** |
| Boundary error | 7% | 7% | **16%** |
| FP-dominant | 8% | 7% | 8% |

SegFormer almost **halves** FN-dominant failures (finds more buildings) but
**doubles** boundary errors. The trade-off is well-characterized.

### 4. SegFormer is 10x more seed-stable than CNNs

Holdout IoU std across 3 seeds: **SegFormer 0.003**, U-Net++ 0.018, U-Net 0.029.
That is, a **single-seed CNN run** can be off by ±3 pt on cross-city
generalization — enough to flip a "better than" conclusion. This is a
methodological finding, not a footnote: any CNN comparison based on one seed
is unreliable at the "which is better" level. SegFormer's stability is
arguably as important as its mean improvement.

### 5. Compute efficiency is non-trivial

| Model | Params | FLOPs | Peak GPU Mem |
|---|---|---|---|
| U-Net | 24.4 M | 31.3 G | 193 MB |
| U-Net++ | 26.1 M | 73.7 G | 457 MB |
| SegFormer-B2 | 24.7 M | 25.2 G* | 292 MB |

U-Net++ uses **2.3x** U-Net's FLOPs for **+1.5 pt** IoU. SegFormer is cheapest
per IoU point. *(fvcore underestimates SegFormer due to attention; caveat in
README §4.)*

## What is NOT included

- **SAM (zero-shot)**: included but only as a **negative result**. SAM ViT-B
  zero-shot reached **IoU = 0.205 ± 0.252** on 25 holdout tiles — a 3.5× gap
  from SegFormer (0.721). Foundation models without in-domain fine-tuning are
  not competitive for building extraction (see README §7.6). Fine-tuning
  (LoRA or decoder) is future work in `IDEAS.md`.
- **WHU Building cross-dataset test**: not evaluated (bandwidth).
- **Multi-seed for CNNs**: only SegFormer got 3 seeds. U-Net's gap with
  SegFormer (~8 pts) exceeds typical seed variance (~1 pt), so this is
  defensible, but a critic could ask.
- **No hyperparameter search**: intentional — protocol-controlled comparison,
  not SOTA chase.

## Reproducibility

- **68 pytest tests**, all passing.
- **`run.ps1` / `run.sh`** wrappers for setup / train / eval / viz.
- **`python -m src.train --dry-run`** trains a 2-epoch model on synthetic data
  (no download needed) as a smoke test.
- **Pinned `requirements.txt`** (torch 2.5.1+cu121, smp 0.4.0, timm 0.9.7,
  transformers 4.44.2).
- **All metrics JSONs** in `results/` are regenerable from checkpoints.

## Questions for the reviewer

1. Is the multi-seed result (std < 1.6% of mean) strong enough to claim
   "seed-robust advantage", or should we add more seeds?
2. The cross-city holdout (vienna + tyrol-w) is **easier** than the val set
   (kitsap). Is this a problem, or an interesting finding worth highlighting?
3. SAM zero-shot gave 0.205 IoU. Is that sufficient as a "foundation model
   negative result", or should we invest ~1 day trying LoRA fine-tuning?
4. The negative results (ensemble/TTA hurt) — should they be featured more
   prominently in the abstract, or are they better as "Discussion" material?
5. "SegFormer loses on small buildings" — is this a fair limitation to
   highlight, or does it reflect threshold choice (0.5) more than architecture?
6. U-Net's seed variance on holdout is 0.029 (4.8%). Is 3 seeds sufficient
   to claim "mean" IoU for CNNs, or should we run 5?
6. U-Net's seed variance on holdout is 0.029 (4.8%). Is 3 seeds sufficient
   to claim "mean" IoU for CNNs, or should we run 5?

## Where to look

- Full documentation: `README.md` (~19 KB, 15 sections)
- Split details: `docs/split.md`
- Figures: `docs/figures/` (8 PNGs)
- Code: `src/` (12 modules, ~2,500 lines)
- Results: `results/` (metrics.csv, extended/*.json)
- Tests: `tests/` (68 tests)
