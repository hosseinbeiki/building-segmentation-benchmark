"""Smoke tests: verify dependencies and core modules import correctly."""
import importlib
from pathlib import Path

import pytest

MODULES = [
    "numpy",
    "pandas",
    "torch",
    "torchvision",
    "segmentation_models_pytorch",
    "transformers",
    "timm",
    "accelerate",
    "rasterio",
    "cv2",
    "skimage",
]


@pytest.mark.parametrize("name", MODULES)
def test_import(name: str) -> None:
    importlib.import_module(name)


def test_torch_cuda_flag_is_bool() -> None:
    import torch
    assert isinstance(torch.cuda.is_available(), bool)


def test_src_config_importable() -> None:
    from src import config
    assert hasattr(config, "load_config")
    assert hasattr(config, "repo_root")


def test_all_configs_loadable() -> None:
    from src.config import load_config

    root = Path(__file__).resolve().parent.parent
    for name in ("unet", "unetpp", "segformer", "samgeo"):
        cfg_path = root / "configs" / f"{name}.yaml"
        assert cfg_path.exists(), f"Missing config: {cfg_path}"
        cfg = load_config(cfg_path)
        assert isinstance(cfg, dict)
        assert "model" in cfg
        assert cfg["model"]["name"] == name


def test_env_and_self_references_expanded() -> None:
    from src.config import load_config

    cfg = load_config("configs/unet.yaml")
    # ${model.name} self-reference must be resolved
    assert "unet" in cfg["output"]["checkpoints_dir"]
    assert "${" not in cfg["output"]["checkpoints_dir"]
    # ${DATA_DIR} env reference must be resolved (no literal ${)
    assert "${" not in cfg["data"]["root"]
