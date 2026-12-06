"""Plot validation IoU per epoch for every run, marking the selected
(best) epoch. Used to inspect the early-peaking checkpoints discussed in
README section 7.0.

Reads ``results/runs/<run>/metrics.csv`` (see collect_run_summaries.py), or
``logs/<run>/metrics.csv`` with ``--runs logs``. Writes
``docs/figures/val_curves.png``.

    python scripts/plot_val_curves.py
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"unetpp": "tab:green", "unet": "tab:blue", "segformer": "tab:red"}


def _family(run: str) -> str:
    for key in ("segformer", "unetpp", "unet"):
        if run.lower().startswith(key):
            return key
    return "unet"


def read_curve(path: Path):
    epochs, iou = [], []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            iou.append(float(row["val_iou"]))
    return epochs, iou


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("results/runs"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures/val_curves.png"))
    args = ap.parse_args()

    files = sorted(f for f in args.runs.glob("*/metrics.csv") if "dryrun" not in f.parent.name.lower())
    if not files:
        print(f"No */metrics.csv under {args.runs}", file=sys.stderr)
        return 1
    fig, ax = plt.subplots(figsize=(8, 5))
    for p in files:
        e, v = read_curve(p)
        fam = _family(p.parent.name)
        ax.plot(e, v, color=COLORS[fam], alpha=0.7, lw=1.2, label=p.parent.name)
        best = max(range(len(v)), key=v.__getitem__)
        ax.scatter([e[best]], [v[best]], color=COLORS[fam], s=40, zorder=3)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val IoU (Kitsap, per-tile mean)")
    ax.set_title("Validation IoU per epoch (dot = selected checkpoint)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
