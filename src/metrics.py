"""Evaluation metrics for binary segmentation.

All metrics operate on raw logits. Binarization: sigmoid(logits) > threshold.
Values are returned as Python floats (mean over the batch) unless suffixed
with ``_per_image``, in which case a 1-D tensor is returned.

Convention: if both prediction and target are empty (no positives), the
per-image score is 1.0 (a project convention; torchmetrics does not
return 1.0 for empty inputs by default).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def _confusion(
    logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pred = (torch.sigmoid(logits) > threshold).float()
    target = (target > 0.5).float()
    tp = (pred * target).sum(dim=(1, 2, 3))
    fp = (pred * (1.0 - target)).sum(dim=(1, 2, 3))
    fn = ((1.0 - pred) * target).sum(dim=(1, 2, 3))
    tn = ((1.0 - pred) * (1.0 - target)).sum(dim=(1, 2, 3))
    return tp, fp, fn, tn


@torch.no_grad()
def iou_per_image(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    tp, fp, fn, _ = _confusion(logits, target, threshold)
    denom = tp + fp + fn
    return torch.where(denom > 0, tp / denom.clamp_min(1e-9), torch.ones_like(tp))


@torch.no_grad()
def dice_per_image(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    tp, fp, fn, _ = _confusion(logits, target, threshold)
    denom = 2.0 * tp + fp + fn
    return torch.where(denom > 0, 2.0 * tp / denom.clamp_min(1e-9), torch.ones_like(tp))


@torch.no_grad()
def precision_per_image(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    tp, fp, _, _ = _confusion(logits, target, threshold)
    denom = tp + fp
    return torch.where(denom > 0, tp / denom.clamp_min(1e-9), torch.ones_like(tp))


@torch.no_grad()
def recall_per_image(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    tp, _, fn, _ = _confusion(logits, target, threshold)
    denom = tp + fn
    return torch.where(denom > 0, tp / denom.clamp_min(1e-9), torch.ones_like(tp))


@torch.no_grad()
def _boundary(mask: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
    """Binary boundary = dilation - erosion (both with the same kernel)."""
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd.")
    pad = kernel_size // 2
    dil = F.max_pool2d(mask, kernel_size, stride=1, padding=pad)
    ero = -F.max_pool2d(-mask, kernel_size, stride=1, padding=pad)
    return (dil - ero).clamp(0.0, 1.0)


@torch.no_grad()
def boundary_iou_per_image(
    logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    kernel_size: int = 5,
) -> torch.Tensor:
    pred = (torch.sigmoid(logits) > threshold).float()
    target = (target > 0.5).float()
    pb = _boundary(pred, kernel_size)
    tb = _boundary(target, kernel_size)
    inter = (pb * tb).sum(dim=(1, 2, 3))
    union = pb.sum(dim=(1, 2, 3)) + tb.sum(dim=(1, 2, 3)) - inter
    return torch.where(union > 0, inter / union.clamp_min(1e-9), torch.ones_like(inter))


@torch.no_grad()
def iou_score(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    return iou_per_image(logits, target, threshold).mean().item()


@torch.no_grad()
def dice_score(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    return dice_per_image(logits, target, threshold).mean().item()


@torch.no_grad()
def precision_score(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    return precision_per_image(logits, target, threshold).mean().item()


@torch.no_grad()
def recall_score(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    return recall_per_image(logits, target, threshold).mean().item()


@torch.no_grad()
def boundary_iou_score(
    logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    kernel_size: int = 5,
) -> float:
    return boundary_iou_per_image(logits, target, threshold, kernel_size).mean().item()


@torch.no_grad()
def hd95_per_image(
    logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    kernel_size: int = 5,
) -> torch.Tensor:
    """Per-image HD95: 95th percentile of bidirectional boundary distances.

    Conventions:
    - Both empty: 0.0 (perfect match)
    - One empty, other non-empty: image diagonal length (worst case)
    - Otherwise: 95th percentile of combined surface distances
    """
    import numpy as np
    from scipy import ndimage as ndi

    pred = (torch.sigmoid(logits) > threshold).float()
    target = (target > 0.5).float()
    pb = _boundary(pred, kernel_size)
    tb = _boundary(target, kernel_size)

    B = pred.size(0)
    H, W = pred.shape[-2], pred.shape[-1]
    diag = float((H * H + W * W) ** 0.5)
    out = torch.zeros(B, dtype=torch.float32)

    for b in range(B):
        pb_np = pb[b, 0].cpu().numpy().astype(bool)
        tb_np = tb[b, 0].cpu().numpy().astype(bool)
        if not pb_np.any() and not tb_np.any():
            out[b] = 0.0
        elif not pb_np.any() or not tb_np.any():
            out[b] = diag
        else:
            d_p2g = ndi.distance_transform_edt(~tb_np)[pb_np]
            d_g2p = ndi.distance_transform_edt(~pb_np)[tb_np]
            all_d = np.concatenate([d_p2g, d_g2p])
            out[b] = float(np.percentile(all_d, 95))
    return out


@torch.no_grad()
def hd95_score(
    logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    kernel_size: int = 5,
) -> float:
    return hd95_per_image(logits, target, threshold, kernel_size).mean().item()


@torch.no_grad()
def all_metrics(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> dict[str, float]:
    """Return a dict of all scalar metrics for one batch."""
    return {
        "iou": iou_score(logits, target, threshold),
        "dice": dice_score(logits, target, threshold),
        "precision": precision_score(logits, target, threshold),
        "recall": recall_score(logits, target, threshold),
        "boundary_iou": boundary_iou_score(logits, target, threshold),
        "hd95": hd95_score(logits, target, threshold),
    }

