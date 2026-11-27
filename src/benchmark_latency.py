"""Benchmark raw forward-pass latency for the three trainable models.

Standards used:
  - batch = 1, tile = 512 x 512 (the inference unit)
  - 10 warmup iterations (fills the GPU pipeline)
  - 50 timed iterations
  - torch.cuda.synchronize() before AND after each iteration
  - AMP disabled (matches evaluate_checkpoint, which uses no autocast)
  - Median reported as the headline number (mean/std/p95 also recorded)

Output: results/extended/latency_benchmark.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from src.config import repo_root
from src.evaluate import load_checkpoint


CHECKPOINTS = {
    "unet":      "checkpoints/unet/best.pt",
    "unetpp":    "checkpoints/unetpp/best.pt",
    "segformer": "checkpoints/segformer/best.pt",
}

N_WARMUP = 10
N_ITERS = 50
TILE = 512
BATCH = 1


def benchmark_one(name: str, ckpt: str, device: torch.device) -> dict:
    model, _ = load_checkpoint(ckpt, device=device)
    model.eval()

    dummy = torch.randn(BATCH, 3, TILE, TILE, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(N_WARMUP):
            _ = model(dummy)
    torch.cuda.synchronize()

    # Timed
    times = []
    with torch.no_grad():
        for _ in range(N_ITERS):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(dummy)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)

    ms = np.array(times) * 1000.0
    return {
        "model": name,
        "checkpoint": ckpt,
        "batch": BATCH,
        "tile_size": TILE,
        "amp": False,
        "n_warmup": N_WARMUP,
        "n_iters": N_ITERS,
        "mean_ms":   round(float(ms.mean()), 3),
        "median_ms": round(float(np.median(ms)), 3),
        "std_ms":    round(float(ms.std(ddof=1)), 3),
        "p95_ms":    round(float(np.percentile(ms, 95)), 3),
        "min_ms":    round(float(ms.min()), 3),
        "max_ms":    round(float(ms.max()), 3),
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for a meaningful latency benchmark")

    device = torch.device("cuda")
    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"settings: batch={BATCH}, tile={TILE}, warmup={N_WARMUP}, iters={N_ITERS}, amp=False\n")

    results = []
    for name, ckpt in CHECKPOINTS.items():
        print(f"[{name}]")
        r = benchmark_one(name, ckpt, device)
        print(f"  median = {r['median_ms']:>7.2f} ms  "
              f"(mean {r['mean_ms']:.2f}, p95 {r['p95_ms']:.2f}, "
              f"std {r['std_ms']:.2f})")
        results.append(r)

    out = repo_root() / "results" / "extended" / "latency_benchmark.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
