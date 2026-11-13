# Detailed Results

Deep-dive analysis supporting the [main README](../README.md).
The README keeps the headline results and key findings; this file
provides the complete extended analysis.

## Contents

1. [Extended findings (R1-R7)](#1-extended-findings-r1-r7)
2. [Quantitative error taxonomy (A4)](#2-quantitative-error-taxonomy-a4)

---

## 1. Extended findings (R1-R7) (R1-R7)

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
