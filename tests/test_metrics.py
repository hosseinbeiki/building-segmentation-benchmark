"""Tests for src/metrics.py."""
import torch

from src.metrics import (
    all_metrics,
    boundary_iou_score,
    dice_score,
    hd95_per_image,
    hd95_score,
    iou_score,
    precision_score,
    recall_score,
)


def _perfect(batch=1, size=32):
    logits = torch.full((batch, 1, size, size), 10.0)
    target = torch.ones(batch, 1, size, size)
    return logits, target


def _wrong(batch=1, size=32):
    logits = torch.full((batch, 1, size, size), 10.0)
    target = torch.zeros(batch, 1, size, size)
    return logits, target


def test_iou_perfect() -> None:
    logits, target = _perfect()
    assert iou_score(logits, target) == pytest.approx(1.0, abs=1e-6)


def test_iou_all_wrong() -> None:
    logits, target = _wrong()
    assert iou_score(logits, target) == pytest.approx(0.0, abs=1e-6)


def test_dice_perfect() -> None:
    logits, target = _perfect()
    assert dice_score(logits, target) == pytest.approx(1.0, abs=1e-6)


def test_precision_recall_perfect() -> None:
    logits, target = _perfect()
    assert precision_score(logits, target) == pytest.approx(1.0, abs=1e-6)
    assert recall_score(logits, target) == pytest.approx(1.0, abs=1e-6)


def test_precision_recall_split() -> None:
    # Predict all 1s, ground truth has one half set.
    logits = torch.full((1, 1, 8, 8), 10.0)
    target = torch.zeros(1, 1, 8, 8)
    target[:, :, :, :4] = 1.0
    # precision = 32/64 = 0.5 ; recall = 32/32 = 1.0
    assert precision_score(logits, target) == pytest.approx(0.5, abs=1e-6)
    assert recall_score(logits, target) == pytest.approx(1.0, abs=1e-6)


def test_boundary_iou_perfect() -> None:
    logits, target = _perfect()
    assert boundary_iou_score(logits, target) == pytest.approx(1.0, abs=1e-6)


def test_boundary_iou_disjoint_squares() -> None:
    # Two non-overlapping squares: both boundaries exist but do not overlap.
    logits = torch.full((1, 1, 32, 32), -10.0)
    logits[:, :, 0:8, 0:8] = 10.0        # pred square: top-left
    target = torch.zeros(1, 1, 32, 32)
    target[:, :, 24:32, 24:32] = 1.0     # GT square: bottom-right
    assert boundary_iou_score(logits, target) == pytest.approx(0.0, abs=1e-6)


def test_boundary_iou_both_empty() -> None:
    # Both empty -> empty boundaries -> convention returns 1.0 (matches torchmetrics).
    logits = torch.full((1, 1, 32, 32), -10.0)
    target = torch.zeros(1, 1, 32, 32)
    assert boundary_iou_score(logits, target) == pytest.approx(1.0, abs=1e-6)


def test_all_metrics_keys() -> None:
    logits, target = _perfect()
    m = all_metrics(logits, target)
    assert set(m.keys()) == {
        "iou", "dice", "precision", "recall", "boundary_iou", "hd95"
    }
    for k, v in m.items():
        if k == "hd95":
            assert v < 2.0
        else:
            assert v == pytest.approx(1.0, abs=1e-6)


def test_empty_both_is_one() -> None:
    logits = torch.full((1, 1, 8, 8), -10.0)
    target = torch.zeros(1, 1, 8, 8)
    assert iou_score(logits, target) == pytest.approx(1.0, abs=1e-6)


import pytest  # noqa: E402  (imported late to keep the top tidy)




def test_hd95_perfect() -> None:
    logits = torch.full((1, 1, 64, 64), -10.0)
    logits[:, :, 20:40, 20:40] = 10.0
    target = torch.zeros(1, 1, 64, 64)
    target[:, :, 20:40, 20:40] = 1.0
    hd = hd95_score(logits, target)
    assert hd < 2.0


def test_hd95_disjoint() -> None:
    logits = torch.full((1, 1, 64, 64), -10.0)
    logits[:, :, 5:15, 5:15] = 10.0
    target = torch.zeros(1, 1, 64, 64)
    target[:, :, 45:55, 45:55] = 1.0
    hd = hd95_score(logits, target)
    assert hd > 20.0


def test_hd95_both_empty() -> None:
    logits = torch.full((1, 1, 64, 64), -10.0)
    target = torch.zeros(1, 1, 64, 64)
    assert hd95_score(logits, target) == 0.0


def test_hd95_one_empty() -> None:
    logits = torch.full((1, 1, 64, 64), -10.0)
    target = torch.zeros(1, 1, 64, 64)
    target[:, :, 20:40, 20:40] = 1.0
    hd = hd95_score(logits, target)
    diag = (64.0 * 64.0 + 64.0 * 64.0) ** 0.5
    assert abs(hd - diag) < 1.0


def test_hd95_per_image_shape() -> None:
    logits = torch.full((2, 1, 32, 32), -10.0)
    target = torch.zeros(2, 1, 32, 32)
    out = hd95_per_image(logits, target)
    assert out.shape == (2,)
