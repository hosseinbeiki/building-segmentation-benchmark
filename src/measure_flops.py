"""Measure FLOPs and peak GPU memory for all three models.

A2 deliverable: complements params/size with compute cost.

Usage:
    python -m src.measure_flops

Writes results/compute.json.
"""
import json
from pathlib import Path

import torch
from fvcore.nn import FlopCountAnalysis

from .config import repo_root
from .evaluate import load_checkpoint
from .models import count_params, model_size_mb

CHECKPOINTS = {
    "unet":      "checkpoints/unet/best.pt",
    "unetpp":    "checkpoints/unetpp/best.pt",
    "segformer": "checkpoints/segformer/best.pt",
}


def _fmt_g(g):
    if g is None:
        return "n/a"
    if g >= 1000:
        return str(round(g, 1)) + " T"
    return str(round(g, 2)) + " G"


def measure_one(name, ckpt, device):
    model, _ = load_checkpoint(ckpt, device=device)
    model.eval()
    x = torch.randn(1, 3, 512, 512, device=device)

    flops = None
    try:
        with torch.no_grad():
            flops = int(FlopCountAnalysis(model, x).total())
    except Exception as e:
        print("  [warn] FlopCount failed: " + str(e))

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = model(x)
    torch.cuda.synchronize()
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

    return {
        "model": name,
        "params_m": round(count_params(model) / 1e6, 2),
        "size_mb": float(model_size_mb(model)),
        "flops": flops,
        "flops_g": round(flops / 1e9, 2) if flops else None,
        "peak_mem_mb": peak_mb,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA required for peak memory measurement")
    print("device: " + str(device))

    results = []
    for name, ckpt in CHECKPOINTS.items():
        print("[" + name + "]")
        r = measure_one(name, ckpt, device)
        print("  params: " + str(r["params_m"]) + " M")
        print("  flops : " + _fmt_g(r["flops_g"]))
        print("  mem   : " + str(r["peak_mem_mb"]) + " MB")
        results.append(r)

    out = repo_root() / "results" / "compute.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print()
    print("Wrote " + str(out))


if __name__ == "__main__":
    main()
