# Detailed Results

Deep-dive analysis supporting the [main README](../README.md).
The README keeps the headline results and key findings; this file
provides the complete extended analysis.

## Contents

1. [Extended findings (R1-R7)](#1-extended-findings-r1-r7)
2. [Quantitative error taxonomy (A4)](#2-quantitative-error-taxonomy-a4)

---

## 1. Extended findings (R1-R7)

### 1.1 Generalization gap (R1)

| Model | In-sample (Austin+Chicago) | Out-of-sample (Kitsap) | Gap |
|---|---|---|---|
| U-Net | 0.724 | 0.604 | **+0.120** |
| U-Net++ | 0.688 | 0.619 | +0.069 |
| SegFormer | 0.753 | 0.688 | **+0.066** |

U-Net overfits training cities most (2x SegFormer's gap). SegFormer generalizes
best. The holdout set being *easier* than Kitsap suggests Kitsap is a
particularly hard domain — a known hazard of single-split validation.

![Per-city IoU](figures/r1_per_city.png)

### 1.2 Threshold sensitivity (R2)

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

![Threshold sweep](figures/r2_threshold_sweep.png)

### 1.3 Size-stratified IoU (R7) — most nuanced finding

| Model | Small (<500px2) | Medium (500-5000) | Large (>5000) |
|---|---|---|---|
| U-Net | **0.248** | 0.496 | 0.654 |
| U-Net++ | 0.189 | 0.517 | **0.697** |
| SegFormer | 0.223 | **0.596** | 0.655 |

- No model is good on small buildings (<0.25).
- SegFormer's advantage comes almost entirely from medium-size (+10 pts over U-Net).
- On large buildings, **U-Net++ beats SegFormer** (0.697 vs 0.655).

![Size-stratified IoU](figures/r7_size_stratified.png)

### 1.4 Ensemble (R5)

**Per-image IoU on the cross-city holdout (Vienna + Tyrol-W, 72 images,
N = 72).** All numbers are computed by the same per-image aggregation
function (`tp/fp/fn` summed per source image, then averaged).

| Configuration | Holdout IoU | Δ vs identity |
|---|---|---|
| SegFormer alone (identity) | **0.7137** | — |
| Uniform 3-model ensemble (U-Net + U-Net++ + SegFormer) | 0.6705 | **−6.0%** |

Uniform ensembling reduces IoU by 6.0% (relative). A plausible but untested
explanation: averaging SegFormer's confident probability map with those of
two CNNs that are ~0.13 IoU weaker moves borderline pixels below the 0.5
threshold. A weighted ensemble (e.g. 0.8·SegFormer + 0.1·U-Net + 0.1·
U-Net++) or a CNN-only ensemble would test this and is recorded in
`IDEAS.md`; uniform
ensembling is reported because it is the parameter-free baseline.

Source: `results/extended/r5_ensemble_holdout.csv` (per-image).
Earlier notes that quoted −13.7% were an artifact of comparing the ensemble's
per-image IoU against a per-tile baseline; both sides are now on per-image.


### 1.5 Test-time augmentation (R4)

**Per-image IoU on the cross-city holdout (Vienna + Tyrol-W, 72 images,
N = 72).** Identity and TTA use the same aggregation function, so the
delta is directly interpretable.

| Mode | Holdout IoU | Δ vs identity |
|---|---|---|
| Identity | 0.7137 | — |
| 3-way flip TTA (identity + h-flip + v-flip, averaged) | **0.7285** | **+2.1%** |

Averaging the three flip views **improves** IoU by 2.1% (relative), a small
but consistent gain. The model was trained with flip augmentation, so the
three predictions are highly correlated. The +1.5 pt difference is from one
seed and has no confidence interval, so it is best read as "TTA does not
hurt and may help slightly"; the mechanism was not investigated. On Kitsap
val the same setup gives +1.3%.

Source: `results/extended/r4_tta_holdout.csv` (per-image).
Earlier notes that quoted −5.8% were an artifact of comparing TTA per-image
IoU against a per-tile baseline; both sides are now on per-image.

---

## 2. Quantitative error taxonomy (A4)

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

![Error taxonomy](figures/a4_error_taxonomy.png)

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
   vehicle false positives from the first two bullets of §10 are architectural, not
   specific to one family.

4. **Small-object failure rates are all low** (~3-4%), despite R7 showing
   that IoU on small buildings is <0.25 for every model. The reconciliation:
   A4 asks what fraction of *tiles* contains a small building (rare), while
   R7 asks how well *those* buildings are segmented (poorly).
