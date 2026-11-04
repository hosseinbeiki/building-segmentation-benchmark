"""Tests for src/models.py. All tests use encoder_weights=None (no download)."""
import pytest
import torch

from src.models import _normalize_arch, build_model, count_params, model_size_mb


@pytest.mark.parametrize(
    "arch,encoder",
    [
        ("Unet", "resnet18"),
        ("UnetPlusPlus", "resnet18"),
    ],
)
def test_forward_cnn(arch: str, encoder: str) -> None:
    cfg = {
        "model": {
            "name": "test",
            "arch": arch,
            "encoder": encoder,
            "encoder_weights": None,
            "in_channels": 3,
            "classes": 1,
        }
    }
    model = build_model(cfg)
    model.eval()
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 1, 128, 128)


def test_forward_segformer() -> None:
    # mit_b0 is the smallest MiT encoder; faster to instantiate than mit_b2.
    cfg = {
        "model": {
            "name": "test",
            "arch": "Segformer",
            "encoder": "mit_b0",
            "encoder_weights": None,
            "in_channels": 3,
            "classes": 1,
        }
    }
    model = build_model(cfg)
    model.eval()
    x = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 1, 128, 128)


def test_unknown_arch_raises() -> None:
    with pytest.raises(ValueError):
        _normalize_arch("resnet-seg")


def test_aliases() -> None:
    assert _normalize_arch("unet++") == "unetpp"
    assert _normalize_arch("UNetPlusPlus") == "unetpp"
    assert _normalize_arch("SegFormer-B2") == "segformer"


def test_count_params_and_size() -> None:
    cfg = {
        "model": {
            "name": "test",
            "arch": "Unet",
            "encoder": "resnet18",
            "encoder_weights": None,
            "in_channels": 3,
            "classes": 1,
        }
    }
    model = build_model(cfg)
    n = count_params(model)
    assert n > 1_000_000  # resnet18 + decoder > 1M params
    size = model_size_mb(model)
    assert size > 0


def test_encoder_weights_override() -> None:
    cfg = {
        "model": {
            "name": "test",
            "arch": "Unet",
            "encoder": "resnet18",
            "encoder_weights": "imagenet",
            "in_channels": 3,
            "classes": 1,
        }
    }
    # Override to None to avoid network access.
    model = build_model(cfg, encoder_weights_override=None)
    assert model is not None
