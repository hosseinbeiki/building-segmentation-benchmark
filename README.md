# building-segmentation-benchmark

A reproducible benchmark comparing **CNN** (U-Net, U-Net++), a **Transformer**
(SegFormer-B2), and their ensemble for building extraction from high-resolution
aerial imagery, with statistically-grounded evaluation and explicit reporting
of negative results.

> **TL;DR** SegFormer-B2 significantly outperforms both CNN baselines
> (delta IoU = +0.070 to +0.082, 95% bootstrap CI excludes 0). Naive
> ensembling and test-time augmentation **hurt** performance — an honest
> negative result in a field dominated by "X beats Y" claims.

> **First time here?** See [`docs/TECHNICAL_SUMMARY.md`](docs/TECHNICAL_SUMMARY.md)
> for a one-page overview; it highlights the headline numbers, the negative
> results, and five open questions for reviewers.

---

## 1. Key Findings

1. **SegFormer-B2 is the strongest model** on both val (Kitsap) and cross-city
   holdout (Vienna + Tyrol-W), and its advantage is **seed-robust**:
   - Val IoU: **0.688** vs 0.604 (U-Net) / 0.619 (U-Net++), or
     **0.685 ± 0.011** over 3 seeds
   - Test holdout IoU: **0.719** vs 0.622 (U-Net) / 0.614 (U-Net++), or
     **0.721 ± 0.003** over 3 seeds
   - Bootstrap test: improvement is **statistically significant** (alpha = 0.05)
   - Even the worst seed (2024, val=0.674) beats both CNNs by >5 pts

2. **U-Net overfits the training cities most** (generalization gap = +0.120),
   while **SegFormer generalizes best** (= +0.066); U-Net++ in between (= +0.069).

3. **SegFormer's advantage is *not* uniform across building sizes.** It dominates
   on medium buildings (0.596 vs 0.496 U-Net), ties on large buildings
   (0.655 vs 0.654 U-Net, but U-Net++ wins at 0.697), and **loses to U-Net on
   small buildings** (0.223 vs 0.248). More nuanced than "transformers are better".

4. **Naive ensembling hurts** (IoU 0.594 vs 0.688 SegFormer alone, **-13.7%**).
   When one model dominates, uniform averaging dilutes its confident predictions.

5. **3-way flip TTA hurts SegFormer** (IoU 0.630 vs 0.688, **-5.8%**). The
   model was trained with flip augmentation, so it is already approximately
   flip-invariant; TTA only adds boundary noise.

6. **Failures are catastrophic, not partial.** Worst-case tiles typically have
   IoU around 0.02 (all-or-nothing misses), not 0.3-0.5. HD95 reflects this:
   SegFormer's HD95 (72.8 px) is **41% lower** than U-Net's (122.7 px), a larger
   gap than the 14% IoU gap. HD95 amplifies tail-risk differences between models.

7. **Cross-city holdout (Vienna + Tyrol-W) is *easier* than Kitsap val.**
   Counter-intuitive but reproducible; Kitsap happens to be a harder domain.

8. **Zero-shot SAM is not competitive** (IoU 0.205 ± 0.252 vs SegFormer's 0.721).
   Without fine-tuning, foundation models cannot perform semantic building
   segmentation. Fine-tuning is the natural next step (see §7.6 and `IDEAS.md`).

> Points 4 and 5 are *negative* results. We report them prominently.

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
| Validation | Kitsap | 36 | Hyperparameter + model selection |
| Holdout test | Vienna, Tyrol-W | 72 | Final held-out evaluation |

Tiling: inference at 512x512 with 64-pixel overlap. Training uses pre-tiled
512x512 PNGs for speed (`src/prepare_tiles.py`).

**Note:** Inria's official test GT is held for the challenge; we therefore use
Vienna + Tyrol-W as a genuine cross-city holdout — the models never saw either
city during training or validation.

Exact image lists for all three splits are in [`docs/split.md`](docs/split.md)
and machine-readable in [`docs/splits/`](docs/splits/) (`train.txt`, `val.txt`,
`test_holdout.txt`, `split.json`). One training image (`austin4.tif`) was
**excluded** after 3 failed download attempts (intermittent CDN timeouts),
reducing train from 72 to 71 images (<1.4% shortfall). This affects no
conclusion; see `docs/split.md` for full rationale.

---

## 4. Models

| # | Model | Params (M) | Size (MB) | FLOPs (G) | Peak GPU Mem (MB) | Library |
|---|---|---|---|---|---|---|
| 1 | **U-Net** (ResNet-34) | 24.4 | 93.2 | 31.3 | 193 | segmentation-models-pytorch 0.4.0 |
| 2 | **U-Net++** (ResNet-34) | 26.1 | 99.5 | 73.7 | 457 | segmentation-models-pytorch 0.4.0 |
| 3 | **SegFormer-B2** (MiT-B2) | 24.7 | 94.3 | 25.2 | 292 | segmentation-models-pytorch 0.4.0 |
| 4 | **SAM (ViT-B, zero-shot)** | 93.7 | 357.7 | 623.4 | 3072 | `segment-anything` 1.0 |

Rows 1-3 use ImageNet-pretrained encoders. Row 4 (SAM) is frozen, zero-shot.

> **SAM (row 4) is zero-shot, no fine-tuning.** Evaluated on 25 random
> holdout tiles (seed=42) with \`SamAutomaticMaskGenerator\` + heuristic post-filtering
> (area ∈ [200, 50000] px, aspect ratio ∈ [0.2, 5]). Result: IoU=0.205 ± 0.252,
> far below trained models. See §7.6 for full analysis; foundation models clearly
> require in-domain fine-tuning for this task. FLOPs and peak GPU memory measured at
batch=1, 512x512 input on the same RTX 3060 Laptop used for training.

> **FLOPs caveat.** `fvcore` does not count attention operations (`softmax`,
> multiplicative gating), pooling, or several elementwise operators. This
> systematically **underestimates SegFormer-B2**, whose transformer blocks are
> dominated by attention: the reported 25.2 G is a *lower bound*. U-Net and
> U-Net++ are mostly convolutional, so their counts (31.3 G, 73.7 G) are close
> to accurate. On this hardware all three fit comfortably in 6 GB VRAM, so
> memory is the binding deployment constraint, not FLOPs.
>
> **Compute efficiency.** U-Net++ costs 2.3x the FLOPs of U-Net (74 G vs 31 G)
> for a +1.5 pt val IoU gain -- poor efficiency. SegFormer-B2 delivers the
> highest IoU at the lowest reported FLOPs (even after correcting for the
> attention underestimate, its true FLOPs are likely below U-Net++).

**SAM-Geo (zero-shot)** was originally in scope but could not be installed on
Windows (GDAL/rasterio conflicts). Documented in section 13 and `IDEAS.md`.

---

## 5. Training Protocol

| Setting | Value |
|---|---|
| Loss | BCE + Dice (0.5 / 0.5) |
| Optimizer | AdamW, lr = 1e-4 (CNN) / 5e-5 (SegFormer) |
| Weight decay | 1e-4 |
| Scheduler | Linear warmup + cosine decay |
| Max epochs | 30 (early stopping patience 10-12) |
| Batch size | 4 (CNN) / 2 (SegFormer), 6 GB VRAM constraint |
| Grad accumulation | 2 (CNN) / 4 (SegFormer) |
| Seed | 42 |
| Mixed precision | AMP (torch.amp) |
| Augmentation | hflip + vflip + rotate90 (p=0.5) + mild color jitter |

Hardware: single RTX 3060 Laptop (6 GB).

---

## 6. Metrics

- **IoU** — primary (per-tile mean)
- **Dice / F1** — harmonic mean
- **Boundary IoU** — IoU within 5-pixel band around boundaries
- **HD95** — 95th percentile of bidirectional boundary distances (px).
  Convention: both empty = 0; one empty = tile diagonal (724 px).
- **Precision / Recall**
- **Inference latency** — ms per 512x512 tile, batch 1 (forward-only)
- **Model size** — MB of FP32 weights

Conventions: both-empty tiles count as IoU=1.0 (torchmetrics-compatible).
Val = 5,184 tiles (36 Kitsap images). Holdout = ~10,368 tiles (72 images).

---

## 7. Main Results (D3)

### Validation (Kitsap, out-of-sample, 5,184 tiles)

| Model | IoU | Dice | Boundary IoU | HD95 (px) | Precision | Recall | ms/tile |
|---|---|---|---|---|---|---|---|
| U-Net | 0.6043 | 0.6947 | 0.4011 | 122.66 | 0.8297 | 0.6823 | 37.85 |
| U-Net++ | 0.6191 | 0.7108 | 0.4036 | 114.70 | 0.8522 | 0.6878 | 38.81 |
| **SegFormer-B2** | **0.6878** | **0.7774** | **0.4208** | **72.81** | 0.8515 | **0.7713** | 38.70 |

### Cross-city Holdout (Vienna + Tyrol-W, ~10,368 tiles)

| Model | IoU | Dice | Boundary IoU | HD95 (px) | Precision | Recall |
|---|---|---|---|---|---|---|
| U-Net | 0.6218 | 0.7135 | 0.3375 | 118.79 | 0.8031 | 0.7431 |
| U-Net++ | 0.6138 | 0.7085 | 0.3431 | 116.44 | 0.8369 | 0.7058 |
| **SegFormer-B2** | **0.7186** | **0.8044** | **0.3753** | **71.22** | **0.8407** | **0.8295** |

### Statistical significance (bootstrap, 1000 resamples, alpha=0.05)

| Comparison | Delta IoU | 95% CI | Significant? |
|---|---|---|---|
| SegFormer - U-Net | **+0.082** | [+0.034, +0.130] | **Yes** |
| SegFormer - U-Net++ | **+0.070** | [+0.022, +0.114] | **Yes** |

Both CIs exclude zero: SegFormer's advantage is statistically significant.

> **Note on latency.** The ms/tile column reports pure forward-pass time
> (batch=1, GPU). The 
esults/metrics.csv values are end-to-end and include
> HD95 computation overhead (~10-15 ms/tile), so they are higher there.

---

### 7.5 Multi-seed validation

To confirm that SegFormer's advantage is not an artifact of a single random
initialization, we retrained SegFormer-B2 with three independent seeds
(42, 123, 2024), keeping data, hyperparameters, and validation subset fixed.

| Metric | Val (36 img, 5,184 tiles) | Holdout (72 img, 10,368 tiles) |
|---|---|---|
| IoU | **0.685 ± 0.011** | **0.721 ± 0.003** |
| Dice | 0.775 ± 0.010 | 0.806 ± 0.002 |
| Boundary IoU | 0.416 ± 0.006 | 0.378 ± 0.005 |
| HD95 (px) | 73.1 ± 3.1 | 71.5 ± 0.6 |

Per-seed IoU:

| Seed | Val | Holdout |
|---|---|---|
| 42 | 0.6878 | 0.7186 |
| 123 | 0.6945 | 0.7239 |
| 2024 | 0.6737 | 0.7210 |
| **Mean ± std** | **0.685 ± 0.011** | **0.721 ± 0.003** |

**Key observations:**

1. **SegFormer's advantage is seed-robust.** Even the worst seed (2024, val IoU=0.674)
   beats both U-Net (0.604) and U-Net++ (0.619) by more than 5 points.
2. **Holdout is exceptionally stable** (0.3 pt spread across three seeds,
   std=0.003). Validation has ~1 pt spread (std=0.011), consistent with its
   smaller sample size (36 vs 72 images).
3. **Precision/recall trade-off shifts by seed.** seed=2024 is conservative
   (P=0.866, R=0.745); seed=123 is aggressive (P=0.844, R=0.785). Overall IoU
   is the same -- the models make *different* errors, not *more* errors.

---

### 7.6 Zero-shot Foundation Model (SAM)

To complete the intended 3-way comparison (CNN vs Transformer vs Foundation
Model), we evaluated **SAM ViT-B** (93.7 M params) in zero-shot mode on 25
random tiles from the holdout set. SAM produces class-agnostic instance
masks; we applied heuristic post-filtering (area ∈ [200, 50000] px,
aspect ratio ∈ [0.2, 5]) to keep building-like masks, then merged them into
a binary prediction. **No fine-tuning, no prompts.**

| Model | IoU | Dice | Boundary IoU | HD95 (px) |
|---|---|---|---|---|
| **SAM ViT-B (zero-shot)** | **0.205 ± 0.252** | 0.280 | 0.114 | 339.1 |
| U-Net (trained) | 0.622 | 0.714 | 0.338 | 118.8 |
| SegFormer-B2 (trained) | **0.721 ± 0.003** | 0.804 | 0.375 | 71.2 |

**Key observations:**

1. **SAM is 3.5× worse than SegFormer** (0.205 vs 0.721 IoU) on the same
   holdout set. This is a decisive negative result: zero-shot foundation
   models are **not competitive** for building extraction without in-domain
   adaptation.

2. **Extreme per-tile instability** (std=0.252): some tiles reach 0.47,
   others 0.00. SAM either segments most buildings well or completely misses
   them — there is no "average" behavior. This is the signature of a
   class-agnostic instance segmenter applied to a semantic task.

3. **Raw mask volume is high, filtered mask count is still high** (166.8 raw
   → 119.6 kept per tile). SAM segments *everything* — trees, roads, cars,
   shadows, building facades. Our heuristic filter (area + aspect) is a
   coarse proxy for "building" and misses most non-building objects.

4. **Why it fails:** SAM is trained on *generic object segmentation* (SA-1B:
   1.1B masks over diverse images) with **no semantic labels**. It has no
   concept of "building vs tree". Its promptable interface is designed for
   interactive use, not automatic semantic segmentation. **Fine-tuning is
   mandatory** for this domain.

5. **RoI-relevant positive takeaway:** SAM still localizes many buildings
   correctly at the mask level (some tiles reach IoU 0.47 with no fine-tuning).
   This suggests that a **lightweight decoder** on top of SAM's frozen encoder
   would likely close much of the gap. We record this as future work in
   `IDEAS.md` (R8 in the extended plan).

**Config used:** `points_per_side=32`, `pred_iou_thresh=0.80`,
`stability_score_thresh=0.90`, `min_mask_region_area=100`. Full per-tile
results in `results/extended/sam_zeroshot.json`.

---

## 8. Extended Findings (R1-R7)

### 8.1 Generalization gap (R1)

| Model | In-sample (Austin+Chicago) | Out-of-sample (Kitsap) | Gap |
|---|---|---|---|
| U-Net | 0.724 | 0.604 | **+0.120** |
| U-Net++ | 0.688 | 0.619 | +0.069 |
| SegFormer | 0.753 | 0.688 | **+0.066** |

U-Net overfits training cities most (2x SegFormer's gap). SegFormer generalizes
best. The holdout set being *easier* than Kitsap suggests Kitsap is a
particularly hard domain — a known hazard of single-split validation.

![Per-city IoU](docs/figures/r1_per_city.png)

### 8.2 Threshold sensitivity (R2)

Best threshold falls in **0.30-0.35**, but gain over 0.50 is tiny (<0.006 IoU).
We keep 0.50 for all comparisons.

> **Note:** Absolute numbers in this subsection differ from §7 because R2 uses
> global pixel-level IoU, not per-tile mean. The offset is stable across models,
> so relative comparisons are unaffected.

| Model | Best thr | IoU@best | IoU@0.50 | Delta |
|---|---|---|---|---|
| U-Net | 0.30 | 0.5245 | 0.5203 | +0.0042 |
| U-Net++ | 0.30 | 0.5497 | 0.5443 | +0.0054 |
| SegFormer | 0.35 | 0.5952 | 0.5925 | +0.0027 |

![Threshold sweep](docs/figures/r2_threshold_sweep.png)

### 8.3 Size-stratified IoU (R7) — most nuanced finding

| Model | Small (<500px2) | Medium (500-5000) | Large (>5000) |
|---|---|---|---|
| U-Net | **0.248** | 0.496 | 0.654 |
| U-Net++ | 0.189 | 0.517 | **0.697** |
| SegFormer | 0.223 | **0.596** | 0.655 |

- No model is good on small buildings (<0.25).
- SegFormer's advantage comes almost entirely from medium-size (+10 pts over U-Net).
- On large buildings, **U-Net++ beats SegFormer** (0.697 vs 0.655).

![Size-stratified IoU](docs/figures/r7_size_stratified.png)

### 8.4 Ensemble (R5) — negative result

| Model | IoU | Precision | Recall |
|---|---|---|---|
| SegFormer (alone) | **0.6878** | 0.8515 | 0.7713 |
| Uniform ensemble (3) | 0.5936 | 0.8327 | 0.6719 |

Uniform ensembling drops IoU by 13.7%. When one model dominates, its confident
predictions are diluted by weaker CNNs at the decision boundary. Weighted
ensembling might help but is out of scope.

### 8.5 Test-time augmentation (R4) — negative result

| Mode | IoU | Dice |
|---|---|---|
| Identity | **0.6878** | 0.7774 |
| 3-way flip TTA | 0.6295 | 0.7662 |

-5.8% IoU. Flip augmentation during training already makes the model
approximately flip-invariant; TTA only adds boundary noise.

---

## 9. Visual Comparison (D4)

Three held-out cross-city examples (Vienna, Tyrol-W). Generated by
`python -m src.make_figures`.

**Example 1 — Vienna:**
![Vienna 1](docs/figures/comparison_holdout_01.png)

**Example 2 — Tyrol-W:**
![Tyrol-W 2](docs/figures/comparison_holdout_02.png)

**Example 3 — Vienna:**
![Vienna 3](docs/figures/comparison_holdout_03.png)

---

## 10. Error Analysis (D6)

Three recurring failure modes across all three models:

### 10.1 False positive on bright non-building surfaces
Large, flat, light-colored surfaces (airport tarmac, light terrain, parking
lots) are often classified as buildings. The segmentation head uses brightness
and rectangularity as low-level features, and these surfaces look similar to
rooftops under certain sun angles.

### 10.2 False positive on small vehicles
Cars and trucks on roads are sometimes classified as small buildings. SegFormer
is slightly more conservative, but the failure persists across all models —
consistent with section 8.3 (all models collapse on objects <500 px2).

### 10.3 False negative on adjacent buildings
When two buildings are adjacent (rowhouses, shared walls), the model detects
one and misses the other. Classic limitation of per-pixel segmentation: no
explicit instance separation.

### 10.4 Failures are catastrophic, not partial
Sorting 5,184 val tiles by IoU gives a **bimodal** distribution: the worst 5
tiles per model all fall in IoU range [0.02, 0.03]; the next bucket jumps
straight to near-perfect. Very few "half-right" cases. **When the model misses
a building, it misses the entire building.**

SegFormer's worst-5 tiles:
![SegFormer failures](docs/figures/r6_failures_segformer.png)

### 10.5 Quantitative error distribution (A4)

Beyond the qualitative categories above, we classify every tile with
GT buildings (3,695 of 5,184) into one of six categories. This turns the
qualitative analysis into a measurement.

| Category | U-Net | U-Net++ | SegFormer |
|---|---|---|---|
| Well segmented (IoU >= 0.7) | 19.24% | 18.76% | **33.37%** |
| Small-object failure | 3.68% | 3.84% | 2.98% |
| FP-dominant | 7.90% | 6.71% | 7.63% |
| FN-dominant | 54.72% | 58.00% | **33.34%** |
| Boundary error | 7.36% | 7.39% | **15.67%** |
| Other | 7.09% | 5.30% | 7.01% |

![Error taxonomy](docs/figures/a4_error_taxonomy.png)

Classification rules (applied in order): empty tiles skipped; well segmented
if IoU >= 0.7; small-object if GT area < 1,000 px and IoU < 0.4; FP-dominant
if FP > 500 and FP > 1.5 * FN; FN-dominant if FN > 500 and FN > 1.5 * FP;
boundary error if IoU >= 0.5 but Boundary IoU < 0.3; otherwise "other".

**Key observations:**

1. **SegFormer almost halves FN-dominant failures** (54.72% -> 33.34%).
   This is the single largest driver of its +10 pt IoU advantage: it simply
   misses far fewer buildings. U-Net++ is even more conservative (58.00%).

2. **SegFormer more than doubles boundary-error tiles** (7.36% -> 15.67%).
   Buildings it finds are often correctly located but less precisely outlined:
   IoU is above 0.5 while Boundary IoU is below 0.3. This is the expected
   trade-off for attention-based segmentation (softer decision boundaries).

3. **FP rates are similar** across models (~7-8%). The bright-surface and
   vehicle false positives from sections 10.1-10.2 are architectural, not
   specific to one family.

4. **Small-object failure rates are all low** (~3-4%), despite R7 showing
   that IoU on small buildings is <0.25 for every model. The reconciliation:
   A4 asks what fraction of *tiles* contains a small building (rare), while
   R7 asks how well *those* buildings are segmented (poorly).


---

## 11. Reproducibility (D7)

### Setup

    # Windows
    .\run.ps1 setup
    # Linux / macOS
    ./run.sh setup

### Dry-run (no dataset needed)

    .\run.ps1 train-dry
    .\run.ps1 eval-dry
    .\run.ps1 viz-dry

### Full pipeline

    .\run.ps1 train --config configs/unet.yaml
    .\run.ps1 train --config configs/unetpp.yaml
    .\run.ps1 train --config configs/segformer.yaml

    .\run.ps1 eval --checkpoint checkpoints/unet/best.pt --split val
    .\run.ps1 eval --checkpoint checkpoints/unetpp/best.pt --split val
    .\run.ps1 eval --checkpoint checkpoints/segformer/best.pt --split val

    python -m src.extended_eval --only r1,r2,r3,r7
    python -m src.make_figures

### Tests

    .\run.ps1 test      # 63 tests, <15 s

### Hardware

All results on a single NVIDIA RTX 3060 Laptop (6 GB VRAM).

| Model | Training time |
|---|---|
| U-Net | ~1.5 h |
| U-Net++ | ~2 h |
| SegFormer-B2 | ~3.5 h |
| Extended eval (R1-R7) | ~1 h |

---

## 12. Repository Structure

    building-segmentation-benchmark/
    |-- README.md
    |-- LICENSE
    |-- requirements.txt
    |-- run.ps1 / run.sh
    |-- IDEAS.md
    |-- docs/figures/          # README figures
    |-- configs/               # YAML per model
    |-- src/
    |   |-- config.py          # YAML + .env loader
    |   |-- data.py            # dataset, tiling, dataloader
    |   |-- prepare_tiles.py   # pre-tile raw .tif -> 512 PNG
    |   |-- models.py          # model factory
    |   |-- losses.py          # BCE + Dice
    |   |-- metrics.py         # IoU / Dice / BoundaryIoU / P / R
    |   |-- train.py           # training loop (resume-safe)
    |   |-- evaluate.py        # checkpoint evaluation
    |   |-- visualize.py       # comparison + overlay figures
    |   |-- extended_eval.py   # R1-R7
    |   `-- make_figures.py    # README figure generation
    |-- tests/                 # 63 pytest tests
    |-- results/               # tracked: metrics.csv, metrics.json, extended/
    |-- data/                  # gitignored
    |-- checkpoints/           # gitignored
    `-- logs/                  # gitignored

---

## 13. Limitations

- **SAM is zero-shot only.** `segment-geospatial` could not be installed on
  Windows (GDAL/rasterio); we used the simpler `segment-anything` package with
  the ViT-B checkpoint instead. Full fine-tuning (LoRA or decoder) is not
  attempted — this would be a separate project (see `IDEAS.md`). Zero-shot SAM
  reached 0.205 IoU (§7.6), confirming that in-domain training is necessary.
- **Single-GPU, single-seed** — all results from one RTX 3060, seed=42.
  Bootstrap CIs quantify sampling noise; multi-seed runs are future work.
- **Small in-sample test (R1)** — 5 images per city (Austin, Chicago).
  Indicative, not definitive.
- **No multi-dataset comparison** — WHU Building (in `IDEAS.md`) not evaluated.
- **No hyperparameter search** — same hyperparameters across models, intentional
  (protocol-controlled comparison).
- **Boundary IoU** — max/erosion approximation with 5-pixel kernel
  (torchmetrics-compatible). Finer metrics (trimap) not implemented.

---

## 14. Citation

    @misc{inria_aerial,
      title  = {Inria Aerial Image Labeling Dataset},
      author = {Maggiori, Emmanuel and others},
      year   = {2017},
      url    = {https://project.inria.fr/aerialimagelabeling/}
    }

Please also cite segmentation-models-pytorch, transformers, and timm.

---

## 15. License

MIT — see [LICENSE](LICENSE).



