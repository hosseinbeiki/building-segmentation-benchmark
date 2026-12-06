"""Copy per-run training summaries from the gitignored ``logs/`` directory
into the tracked ``results/runs/`` directory, so that the epoch table in
README section 7.0 can be verified by readers.

For every ``logs/<model>/`` that has a ``summary.json`` this copies
``summary.json`` and ``metrics.csv`` to ``results/runs/<model>/`` and writes
``results/runs/index.csv`` (model, epochs_run, best_epoch, best_metric).
Runs whose name contains "dryrun" are skipped, and runs already copied are kept
(never silently overwritten) unless ``--force`` is given.

    python scripts/collect_run_summaries.py
    python scripts/collect_run_summaries.py --logs logs --out results/runs
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path


def collect(logs: Path, out: Path, force: bool = False) -> int:
    rows = []
    for summary_path in sorted(logs.glob("*/summary.json")):
        run = summary_path.parent
        if "dryrun" in run.name.lower():
            continue  # synthetic smoke-test runs are not results
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        dest = out / run.name
        if (dest / "summary.json").exists() and not force:
            print(f"  KEEP {run.name}: results/runs copy already exists (use --force to overwrite)")
            summary = json.loads((dest / "summary.json").read_text(encoding="utf-8"))
            rows.append({
                "run": run.name,
                "model": summary.get("model", run.name),
                "epochs_run": summary.get("epochs_run"),
                "best_epoch": summary.get("best_epoch"),
                "best_metric": summary.get("best_metric"),
                "metric_name": summary.get("metric_name"),
            })
            continue
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(summary_path, dest / "summary.json")
        if (run / "metrics.csv").exists():
            shutil.copy2(run / "metrics.csv", dest / "metrics.csv")
        rows.append({
            "run": run.name,
            "model": summary.get("model", run.name),
            "epochs_run": summary.get("epochs_run"),
            "best_epoch": summary.get("best_epoch"),
            "best_metric": summary.get("best_metric"),
            "metric_name": summary.get("metric_name"),
        })
    if not rows:
        print(f"No */summary.json found under {logs}", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    with (out / "index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Collected {len(rows)} runs -> {out}")
    for r in rows:
        print(f"  {r['run']:<22} epochs_run={r['epochs_run']:<3} best_epoch={r['best_epoch']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", type=Path, default=Path("logs"))
    ap.add_argument("--out", type=Path, default=Path("results/runs"))
    ap.add_argument("--force", action="store_true",
                    help="Overwrite runs already present in --out (default: keep them).")
    args = ap.parse_args()
    return collect(args.logs, args.out, force=args.force)


if __name__ == "__main__":
    sys.exit(main())
