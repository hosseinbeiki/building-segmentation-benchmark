# building-segmentation-benchmark

A reproducible benchmark comparing **CNN** (U-Net, U-Net++), **Transformer**
(SegFormer-B2), and a **zero-shot foundation model** (SAM-Geo) for building
extraction from high-resolution aerial imagery.

> **Status:** pipeline complete; full training runs and final results are
> being populated. Sections marked **[TODO]** are pending the real-data runs.

---

## 1. Motivation

Building footprint extraction from aerial imagery is a canonical dense-prediction
task. Architectural families (CNN vs. Transformer vs. foundation models) each
have strong published claims, but head-to-head evaluations under *identical*
data, training protocol, and metrics are rare. This repository provides such a
comparison.

**Scope-locked deliverables** are listed in §8. Anything outside that list
belongs in `IDEAS.md`, not in this repository.

---

## 2. Datasets

| Dataset | Role | Source |
|---|---|---|
| **Inria Aerial Image Labeling** | Primary (train / val / test) | <https://project.inria.fr/aerialimagelabeling/> |
| **WHU Building** *(optional)* | Cross-dataset generalization (Phase 2) | <https://gpcv.whu.edu.cn/data/building_dataset.html> |

See `data/README.md` for the expected directory layout.

**Spatial split.** Train/val are separated **by city** (not randomly) to test
generalization to unseen urban layouts. By default, `kitsap` is held out for
validation; all remaining cities form the training set.

**Tiling.** Inference uses 512×512 tiles with 64 px overlap. Training uses
random 512×512 crops.

---

## 3. Models

| # | Model | Role | Library |
|---|---|---|---|
| 1 | **U-Net** (ResNet-34) | Classic CNN baseline | `segmentation-models-pytorch` |
| 2 | **U-Net++** (ResNet-34) | Improved CNN | `segmentation-models-pytorch` |
| 3 | **SegFormer-B2** | Transformer representative | `segmentation-models-pytorch` |
| 4 | **SAM-Geo** | Zero-shot foundation model | `segment-geospatial` |

All CNN/Transformer models use **ImageNet-pretrained** encoders. SAM-Geo is
evaluated **zero-shot** (no fine-tuning).

---

## 4. Training protocol (identical for models 1–3)

| Setting | Value |
|---|---|
| Loss | BCE + Dice (0.5 / 0.5) |
| Optimizer | AdamW, lr = 1e-4, wd = 1e-4 |
| Scheduler | Linear warmup + cosine decay (per optimizer step) |
| Max epochs | 50 with early stopping (patience = 10, monitor = `val_iou`) |
| Batch size | Config-dependent (4 for SegFormer-B2, 8 for CNNs on 6 GB VRAM) |
| Grad accum | SegFormer uses `grad_accum_steps = 2` to fit 6 GB |
| Seed | 42 (all models, all runs) |
| Mixed precision | AMP (torch.amp) |

---

## 5. Metrics

- **IoU** — primary segmentation quality.
- **Dice / F1** — harmonic mean of precision & recall.
- **Boundary IoU** — IoU restricted to a 5-px band around object boundaries.
- **Precision / Recall** — class-imbalance and error-type analysis.
- **Inference latency** — ms per 512×512 tile (batch size 1, GPU).
- **Model size** — MB of FP32 weights.
- **Per-city IoU** — generalization across urban layouts.

---

## 6. Results

> **[TODO]** Table will be populated after full training runs on Inria.

| Model | Params (M) | Size (MB) | IoU | Dice | Boundary IoU | Precision | Recall | ms/tile |
|---|---|---|---|---|---|---|---|---|
| U-Net (R34)      | — | — | — | — | — | — | — | — |
| U-Net++ (R34)    | — | — | — | — | — | — | — | — |
| SegFormer-B2     | — | — | — | — | — | — | — | — |
| SAM-Geo (zero-shot) | — | — | — | — | — | — | — | — |

### Visual comparison

> **[TODO]** 4–6 figures will be placed here (`docs/figures/*.png`), each showing
> `input | ground truth | prediction` side-by-side.

### Error analysis

> **[TODO]** 3–5 recurring failure patterns with a visual example each. Candidates:
> narrow gaps between buildings, occluded rooftops, dense low-rise clusters,
> unusual roof materials, image seams.

---

## 7. How to run

### Windows

```powershell
.\run.ps1 setup
.\run.ps1 train-dry                      # end-to-end sanity check
.\run.ps1 train --config configs/unet.yaml
.\run.ps1 eval --checkpoint checkpoints/unet/best.pt --split val
.\run.ps1 viz --checkpoint checkpoints/unet/best.pt --split val
.\run.ps1 test
Linux / macOS
./run.sh setup
./run.sh train-dry
./run.sh train --config configs/unet.yaml
./run.sh eval --checkpoint checkpoints/unet/best.pt --split val
./run.sh viz --checkpoint checkpoints/unet/best.pt --split val
./run.sh test

Direct Python (no wrapper)


python -m src.train --config configs/unet.yaml --epochs 50
python -m src.evaluate --checkpoint checkpoints/unet/best.pt --split test
python -m src.visualize --checkpoint checkpoints/unet/best.pt --split val --n-samples 6

---

## 8. Deliverables (D1–D7)
IDDeliverableStatus
D1Repo with standard structure (src/, configs/, tests/, README.md, requirements.txt)✅
D2Train 3 models + evaluate SAM-Geo; results in results/⏳ pending real data
D3Comparison table in README (all metrics + time + size)⏳ dependent on D2
D44–6 visual figures in README⏳ dependent on D2
D5English README (this file)✅ (skeleton; will fill after D2)
D6Error analysis (≥3 error types with visual examples)⏳ dependent on D2
D7Reproducibility: run.ps1 / run.sh / requirements.txt✅

---

## 9. Repository structure

building-segmentation-benchmark/
├── README.md                  # this file
├── LICENSE                    # MIT
├── requirements.txt           # pinned versions
├── run.ps1 / run.sh           # entry points (Windows / Unix)
├── IDEAS.md                   # out-of-scope backlog
├── .env.example               # env template (personal paths go to .env)
├── configs/                   # one YAML per model
│   ├── unet.yaml
│   ├── unetpp.yaml
│   ├── segformer.yaml
│   └── samgeo.yaml
├── src/
│   ├── config.py              # YAML + .env loader
│   ├── data.py                # dataset, tiling, dataloader
│   ├── models.py              # model factory
│   ├── losses.py              # BCE+Dice
│   ├── metrics.py             # IoU / Dice / BoundaryIoU / P / R
│   ├── train.py               # training loop
│   ├── evaluate.py            # checkpoint evaluation
│   └── visualize.py           # comparison + overlay figures
├── tests/                     # pytest suite
├── data/                      # (gitignored) raw + processed datasets
├── checkpoints/               # (gitignored) model weights
├── logs/                      # (gitignored) training logs / metrics CSVs
└── results/                   # (partially tracked) metrics + figures

---
## 10. Limitations

Hardware: this benchmark was run on a single 6 GB laptop GPU. SegFormer-B2
uses a smaller batch size (grad_accum_steps = 2) to fit.

Dataset: Inria only (primary). WHU is optional and may not be included
depending on time.

Boundary IoU: implemented via max/avg-pool morphological operations
(torchmetrics-compatible convention; both-empty → 1.0).

SAM-Geo: evaluated zero-shot only. Fine-tuning is explicitly out of scope
(see IDEAS.md).

---

## 11. Citation

If you use this benchmark, please cite the datasets and model libraries used:

@misc{inria_aerial,
  title  = {Inria Aerial Image Labeling Dataset},
  author = {Maggiori, Emmanuel and others},
  year   = {2017},
  url    = {https://project.inria.fr/aerialimagelabeling/}
}

---
## 12. License

MIT — see LICENSE.
