"""Losses for binary building segmentation."""
from __future__ import annotations

import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """Soft Dice loss on sigmoid probabilities.  Returns ``1 - mean_dice``."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        target = target.float()
        num = 2.0 * (prob * target).sum(dim=(1, 2, 3))
        den = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + self.eps
        dice = num / den
        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    """Weighted sum of BCEWithLogits and Dice loss (per scope: 0.5 + 0.5)."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        if bce_weight < 0 or dice_weight < 0:
            raise ValueError("Weights must be non-negative.")
        if bce_weight + dice_weight <= 0:
            raise ValueError("At least one weight must be > 0.")
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bw = float(bce_weight)
        self.dw = float(dice_weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.bw * self.bce(logits, target.float()) + self.dw * self.dice(logits, target)


def build_loss(cfg: dict) -> BCEDiceLoss:
    """Build the loss from a config dict (``cfg['loss']``)."""
    lc = cfg.get("loss", {}) or {}
    return BCEDiceLoss(
        bce_weight=float(lc.get("bce_weight", 0.5)),
        dice_weight=float(lc.get("dice_weight", 0.5)),
    )
