"""Building segmentation benchmark package.

Entry-point modules (``train``, ``evaluate``, ``visualize``, ``sam_zeroshot``)
are intentionally NOT re-exported here to avoid import side-effects when
running them via ``python -m src.<module>``. Import them explicitly::

    from src.train import fit, set_seed
    from src.evaluate import evaluate_checkpoint
"""

__version__ = "0.1.0"

from .config import load_config, repo_root  # noqa: F401
from .models import build_model, count_params, model_size_mb  # noqa: F401
from .losses import BCEDiceLoss, DiceLoss, build_loss  # noqa: F401
from .metrics import (  # noqa: F401
    all_metrics,
    boundary_iou_score,
    dice_score,
    iou_score,
    precision_score,
    recall_score,
)

__all__ = [
    "__version__",
    "load_config",
    "repo_root",
    "build_model",
    "count_params",
    "model_size_mb",
    "BCEDiceLoss",
    "DiceLoss",
    "build_loss",
    "all_metrics",
    "boundary_iou_score",
    "dice_score",
    "iou_score",
    "precision_score",
    "recall_score",
]
