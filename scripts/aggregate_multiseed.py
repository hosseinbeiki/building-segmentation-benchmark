"""Aggregate per-seed evaluation results into mean / std tables.

Input : results/extended/multiseed_eval.json   (python -m src.eval_multiseed)
Output: results/extended/multiseed_summary.json and multiseed_summary.csv

For every model family (unet, unetpp, segformer) and every metric on val and
holdout it reports mean, sample std (ddof=1), min, max, CV and the per-seed
values. Seeds are taken from the model names ("unet" = seed 42,
"unet_seed123" = seed 123, ...).

If an older ``all_multiseed_summary.json`` is present, the per-seed numbers
are compared with it and any difference larger than --tol is printed, so you
can verify that the regenerated numbers match the ones previously reported.

    python scripts/aggregate_multiseed.py
    python scripts/aggregate_multiseed.py --in results/extended/multiseed_eval.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

FAMILIES = ("unet", "unetpp", "segformer")
# (output key, accessor on one eval entry)
METRICS = {
    "val": {
        "iou": lambda e: e["val"]["iou"],
        "dice": lambda e: e["val"]["dice"],
        "boundary_iou": lambda e: e["val"]["boundary_iou"],
        "hd95": lambda e: e["val_hd95"],
        "precision": lambda e: e["val"]["precision"],
        "recall": lambda e: e["val"]["recall"],
    },
    "holdout": {
        "iou": lambda e: e["holdout"]["iou"],
        "dice": lambda e: e["holdout"]["dice"],
        "boundary_iou": lambda e: e["holdout"]["boundary_iou"],
        "hd95": lambda e: e["holdout_hd95"],
        "precision": lambda e: e["holdout"]["precision"],
        "recall": lambda e: e["holdout"]["recall"],
    },
}


def parse_name(name: str) -> tuple[str, int]:
    m = re.fullmatch(r"(unet|unetpp|segformer)(?:_seed(\d+))?", name)
    if not m:
        raise ValueError(f"Unrecognised model name: {name!r}")
    return m.group(1), int(m.group(2) or 42)


def _stats(per_seed: dict[int, float]) -> dict:
    vals = [per_seed[s] for s in sorted(per_seed)]
    mean = statistics.fmean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "cv_percent": round(100 * std / mean, 2) if mean else None,
        "min": min(vals),
        "max": max(vals),
        "n_seeds": len(vals),
        "per_seed": {str(s): per_seed[s] for s in sorted(per_seed)},
    }


def aggregate(entries: list[dict]) -> dict:
    by_family: dict[str, dict[int, dict]] = {f: {} for f in FAMILIES}
    for e in entries:
        fam, seed = parse_name(e["model"])
        by_family[fam][seed] = e
    out: dict = {}
    for fam, seeds in by_family.items():
        if not seeds:
            continue
        out[fam] = {"seeds": sorted(seeds)}
        for split, metrics in METRICS.items():
            out[fam][split] = {
                m: _stats({s: float(getter(e)) for s, e in seeds.items()})
                for m, getter in metrics.items()
            }
    return out


def compare_legacy(summary: dict, legacy_path: Path, tol: float) -> int:
    """Compare per-seed values with the older all_multiseed_summary.json."""
    if not legacy_path.exists():
        return 0
    legacy = json.loads(legacy_path.read_text(encoding="utf-8-sig"))
    mapping = {"v_iou": ("val", "iou"), "v_dice": ("val", "dice"),
               "v_biou": ("val", "boundary_iou"), "v_hd95": ("val", "hd95"),
               "h_iou": ("holdout", "iou"), "h_dice": ("holdout", "dice"),
               "h_biou": ("holdout", "boundary_iou"), "h_hd95": ("holdout", "hd95")}
    n_diff = n_cmp = 0
    for fam, metrics in legacy.items():
        for key, (split, m) in mapping.items():
            old = metrics.get(key, {}).get("per_seed", {})
            new = summary.get(fam, {}).get(split, {}).get(m, {}).get("per_seed", {})
            for seed, v_old in old.items():
                if seed not in new:
                    continue
                n_cmp += 1
                # HD95 is stored with 2 decimals in multiseed_eval.json (rounding error <= 0.005 px)
                limit = max(tol, 0.01) if m == "hd95" else tol
                if abs(float(v_old) - float(new[seed])) > limit:
                    n_diff += 1
                    print(f"  DIFF {fam} {split}.{m} seed {seed}: legacy {v_old} vs new {new[seed]}")
    print(f"Compared {n_cmp} per-seed values with {legacy_path.name}: "
          f"{n_diff} differ by more than {tol}.")
    return n_diff


def write_csv(summary: dict, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "split", "metric", "mean", "std", "cv_percent", "min", "max", "n_seeds"])
        for fam, d in summary.items():
            for split in ("val", "holdout"):
                for m, st in d[split].items():
                    w.writerow([fam, split, m, st["mean"], st["std"], st["cv_percent"],
                                st["min"], st["max"], st["n_seeds"]])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", type=Path, default=Path("results/extended/multiseed_eval.json"))
    ap.add_argument("--out", type=Path, default=Path("results/extended/multiseed_summary.json"))
    ap.add_argument("--legacy", type=Path, default=Path("results/extended/all_multiseed_summary.json"))
    ap.add_argument("--tol", type=float, default=6e-4,
                    help="tolerance for the legacy comparison (HD95 uses at least 0.01 px)")
    args = ap.parse_args()

    if not args.inp.exists():
        print(f"{args.inp} not found. Run `python -m src.eval_multiseed` first.", file=sys.stderr)
        return 1
    entries = json.loads(args.inp.read_text(encoding="utf-8"))
    summary = aggregate(entries)
    missing = [f for f in FAMILIES if f not in summary or summary[f]["val"]["iou"]["n_seeds"] < 3]
    if missing:
        print(f"WARNING: fewer than 3 seeds for: {missing}", file=sys.stderr)
    compare_legacy(summary, args.legacy, args.tol)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(summary, args.out.with_suffix(".csv"))
    print(f"Wrote {args.out} and {args.out.with_suffix('.csv').name}")
    for fam, d in summary.items():
        h, v = d["holdout"]["iou"], d["val"]["iou"]
        print(f"  {fam:<10} val {v['mean']:.4f} ± {v['std']:.4f} | holdout {h['mean']:.4f} ± {h['std']:.4f} "
              f"(CV {h['cv_percent']}%, n={h['n_seeds']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
