"""Tests for src/losses.py."""
import pytest
import torch

from src.losses import BCEDiceLoss, DiceLoss, build_loss


def test_dice_loss_zero_on_perfect() -> None:
    logits = torch.tensor([[[[10.0, -10.0], [-10.0, 10.0]]]])
    target = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    loss = DiceLoss()(logits, target)
    assert loss.item() < 1e-3


def test_dice_loss_one_on_flipped() -> None:
    logits = torch.tensor([[[[10.0, -10.0], [-10.0, 10.0]]]])
    target = torch.tensor([[[[0.0, 1.0], [1.0, 0.0]]]])
    loss = DiceLoss()(logits, target)
    assert loss.item() > 0.99


def test_bcedice_positive() -> None:
    logits = torch.randn(2, 1, 16, 16)
    target = (torch.rand(2, 1, 16, 16) > 0.5).float()
    loss = BCEDiceLoss()(logits, target)
    assert torch.isfinite(loss)
    assert loss.item() > 0


def test_bcedice_zero_on_confident_correct() -> None:
    logits = torch.full((1, 1, 8, 8), 20.0)
    target = torch.ones(1, 1, 8, 8)
    loss = BCEDiceLoss()(logits, target)
    assert loss.item() < 0.01


def test_invalid_weights() -> None:
    with pytest.raises(ValueError):
        BCEDiceLoss(bce_weight=-0.1, dice_weight=0.5)
    with pytest.raises(ValueError):
        BCEDiceLoss(bce_weight=0.0, dice_weight=0.0)


def test_build_loss_from_cfg() -> None:
    loss = build_loss({"loss": {"bce_weight": 0.3, "dice_weight": 0.7}})
    assert isinstance(loss, BCEDiceLoss)
    assert loss.bw == 0.3 and loss.dw == 0.7


def test_build_loss_defaults() -> None:
    loss = build_loss({})
    assert loss.bw == 0.5 and loss.dw == 0.5
