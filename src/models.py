"""Model factory.

Builds one of three trainable segmentation models from a YAML config:
U-Net, U-Net++, SegFormer-B2.  SAM-Geo (zero-shot) is handled separately
in ``src/sam_zeroshot.py`` because it has no training pipeline.
"""
from __future__ import annotations

from typing import Union

import torch.nn as nn

try:
    import segmentation_models_pytorch as smp
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "segmentation-models-pytorch is required. Install with "
        "`pip install segmentation-models-pytorch>=0.4.0`."
    ) from e


_ARCH_MAP = {
    "unet": smp.Unet,
    "unetpp": smp.UnetPlusPlus,
    "segformer": smp.Segformer,
}

_ARCH_ALIASES = {
    "unet++": "unetpp",
    "unetplusplus": "unetpp",
    "segformer-b2": "segformer",
}


def _normalize_arch(name: str) -> str:
    key = name.strip().lower()
    key = _ARCH_ALIASES.get(key, key)
    if key not in _ARCH_MAP:
        raise ValueError(
            f"Unknown architecture '{name}'. "
            f"Supported: {sorted(_ARCH_MAP.keys())} (aliases: {sorted(_ARCH_ALIASES)})"
        )
    return key


def build_model(cfg: dict, encoder_weights_override: Union[str, None, bool] = False) -> nn.Module:
    """Instantiate a segmentation model from a config dict.

    Parameters
    ----------
    cfg : dict
        Loaded YAML config (must contain ``cfg["model"]`` with ``arch``,
        ``encoder``, optionally ``encoder_weights``, ``in_channels``, ``classes``).
    encoder_weights_override : str | None | False
        If ``False`` (default), use the value from the config.
        If ``None``, force no pretrained weights (used in tests).
        If a string (e.g. ``"imagenet"``), force that.
    """
    m = cfg["model"]
    arch_key = _normalize_arch(m["arch"])
    arch_cls = _ARCH_MAP[arch_key]

    if encoder_weights_override is not False:
        encoder_weights = encoder_weights_override
    else:
        encoder_weights = m.get("encoder_weights", None)

    kwargs = dict(
        encoder_name=m.get("encoder"),
        encoder_weights=encoder_weights,
        in_channels=int(m.get("in_channels", 3)),
        classes=int(m.get("classes", 1)),
    )
    activation = m.get("activation")
    if activation:
        kwargs["activation"] = activation

    return arch_cls(**kwargs)


def count_params(model: nn.Module, trainable_only: bool = True) -> int:
    """Count (trainable) parameters."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def model_size_mb(model: nn.Module) -> float:
    """Approximate on-disk size of the model weights in MB (FP32)."""
    n = count_params(model, trainable_only=False)
    return round(n * 4 / (1024 * 1024), 2)
