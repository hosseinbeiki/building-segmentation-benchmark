"""Evaluate all nine trained checkpoints (3 models x 3 seeds) on val + holdout.

Results go to ``results/extended/multiseed_eval.json`` and are saved after EACH
model; models already present in that file are skipped, so an interrupted run
can simply be started again. (If the file does not exist yet but the legacy
``cnn_multiseed_eval.json`` from the first four-model version does, its entries
are imported - they were produced by the same evaluation function.)

    python -m src.eval_multiseed                      # all missing models
    python -m src.eval_multiseed --only segformer_seed123
    python -m src.eval_multiseed --force              # re-evaluate everything

Then run ``python scripts/aggregate_multiseed.py`` to build the mean / std
tables used in README section 7.4.
"""
import argparse
import json
from pathlib import Path

import torch
from src.config import repo_root
from src.data import InriaTiledDataset, list_holdout_samples, list_inria_samples, spatial_split_by_city
from src.evaluate import load_checkpoint, evaluate_checkpoint
from torch.utils.data import DataLoader


CHECKPOINTS = [
    (name, f"checkpoints/{name}/best.pt")
    for name in (
        "unet", "unet_seed123", "unet_seed2024",
        "unetpp", "unetpp_seed123", "unetpp_seed2024",
        "segformer", "segformer_seed123", "segformer_seed2024",
    )
]

OUT_NAME = "multiseed_eval.json"
LEGACY_NAME = "cnn_multiseed_eval.json"


def _round_entry(name, m_val, m_ho):
    keys = ("iou", "dice", "boundary_iou", "precision", "recall")
    return {
        "model": name,
        "val": {k: round(float(m_val[k]), 4) for k in keys},
        "val_hd95": round(float(m_val["hd95"]), 2),
        "holdout": {k: round(float(m_ho[k]), 4) for k in keys},
        "holdout_hd95": round(float(m_ho["hd95"]), 2),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=None, help="evaluate only these model names")
    ap.add_argument("--force", action="store_true", help="re-evaluate models already in the output file")
    args = ap.parse_args()

    out = repo_root() / "results" / "extended" / OUT_NAME
    legacy = out.with_name(LEGACY_NAME)
    results = []
    if out.exists() and not args.force:
        results = json.loads(out.read_text(encoding="utf-8"))
    elif legacy.exists() and not args.force:
        results = json.loads(legacy.read_text(encoding="utf-8"))
        print(f"Imported {len(results)} models from legacy {legacy.name}")
    done = {r["model"] for r in results}

    todo = [(n, c) for n, c in CHECKPOINTS
            if (args.only is None or n in args.only) and (args.force or n not in done)]
    if not todo:
        print(f"Nothing to do: {sorted(done)} already in {out}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = repo_root() / "data" / "raw" / "inria"
    all_s = list_inria_samples(root, "train", require_masks=True)
    _, val_s = spatial_split_by_city(all_s, val_city="kitsap")
    val_loader = DataLoader(
        InriaTiledDataset(val_s, tile_size=512, overlap=64),
        batch_size=4, shuffle=False, num_workers=0, pin_memory=False,
    )
    ho_loader = DataLoader(
        InriaTiledDataset(list_holdout_samples(root), tile_size=512, overlap=64),
        batch_size=4, shuffle=False, num_workers=0, pin_memory=False,
    )

    for name, ckpt in todo:
        ckpt_p = repo_root() / ckpt
        if not ckpt_p.exists():
            print(f"  SKIP {name}: not found")
            continue
        print(f"\n[{name}]", flush=True)
        model, _ = load_checkpoint(ckpt, device=device)
        m_val = evaluate_checkpoint(model, val_loader, device, split="val")
        m_ho = evaluate_checkpoint(model, ho_loader, device, split="test_holdout")
        print(f"  val={m_val['iou']:.4f}  ho={m_ho['iou']:.4f}", flush=True)
        results = [r for r in results if r["model"] != name] + [_round_entry(name, m_val, m_ho)]
        order = {n: i for i, (n, _) in enumerate(CHECKPOINTS)}
        results.sort(key=lambda r: order.get(r["model"], 99))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")   # saved after every model
        print(f"  saved -> {out} ({len(results)}/{len(CHECKPOINTS)} models)", flush=True)

    print(f"\nWrote {out}  ({len(results)}/{len(CHECKPOINTS)} evaluated)")


if __name__ == "__main__":
    main()
