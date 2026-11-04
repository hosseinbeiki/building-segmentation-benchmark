# Data

This directory holds all datasets locally. It is **not** tracked by Git (see `.gitignore`).

## Expected layout after download

```
data/
|-- raw/
|   |-- inria/               # Inria Aerial Image Labeling
|   |   |-- train/
|   |   |   |-- images/
|   |   |   `-- gt/
|   |   `-- test/
|   |       `-- images/
|   `-- whu/                 # optional (generalization only)
|-- processed/               # cached 512x512 tiles (overlap=64)
`-- splits/                  # spatial train/val/test manifests (JSON)
```

## Dataset sources

- Inria Aerial Image Labeling: <https://project.inria.fr/aerialimagelabeling/>
- WHU Building Dataset (optional): <https://gpcv.whu.edu.cn/data/building_dataset.html>

Download and preprocessing steps are documented in the repository root `README.md`.
