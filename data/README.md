# Data layout

Data are **not** tracked (Inria is licensed; see `.gitignore`).

1. Download *Inria Aerial Image Labeling* (Maggiori et al., 2017). The results
   in this repository were produced from the Hugging Face mirror
   `blanchon/INRIA-Aerial-Image-Labeling`; the official source is
   <https://project.inria.fr/aerialimagelabeling/>. Place the
   180 labelled tiles under:

       data/raw/inria/train/images/*.tif     # austin1.tif ... vienna36.tif
       data/raw/inria/train/gt/*.tif

2. Create the cross-city holdout (copies Vienna + Tyrol-W, 72 pairs):

       python scripts/prepare_holdout.py

   which fills `data/raw/inria/test_holdout/{images,gt}/`.

3. Pre-tile the training images (Austin + Chicago only):

       python -m src.prepare_tiles

City roles (train = Austin, Chicago; val = Kitsap; holdout = Vienna, Tyrol-W)
are enforced in code (`src/data.py`) and in every config, **not** by the
physical contents of `train/`. See `docs/split.md`.

`DATA_DIR` in `.env` relocates everything under `data/`.
