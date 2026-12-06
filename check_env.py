"""Environment sanity check."""
import importlib, sys

def v(mod):
    for attr in ("__version__", "VERSION", "version"):
        if hasattr(mod, attr):
            return str(getattr(mod, attr))
    return "n/a"

mods = [
    "numpy","pandas","scipy","sklearn","matplotlib","seaborn","PIL","yaml","dotenv","tqdm",
    "torch","torchvision","segmentation_models_pytorch","transformers","timm","accelerate",
    "rasterio","cv2","skimage","pytest","black","isort",
]
print(f"Python: {sys.version.split()[0]}")
print("-" * 60)
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"[OK]   {m:32s} {v(mod)}")
    except Exception as e:
        print(f"[FAIL] {m:32s} {e}")

print("-" * 60)
try:
    import torch
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device   : {torch.cuda.get_device_name(0)}")
        x = torch.randn(2, 3).cuda()
        print(f"GPU smoke     : {(x @ x.T).sum().item()}")
except Exception as e:
    print(f"CUDA check failed: {e}")
