import pickle
import sys
import numpy as np


def summarize(obj, name="root", depth=0):
    pad = "  " * depth
    if isinstance(obj, dict):
        print(f"{pad}{name}: dict (keys={list(obj.keys())})")
        for k, v in obj.items():
            summarize(v, str(k), depth + 1)
    elif isinstance(obj, (list, tuple)):
        print(f"{pad}{name}: {type(obj).__name__} (len={len(obj)})")
        if len(obj) > 0:
            summarize(obj[0], f"{name}[0]", depth + 1)
    elif isinstance(obj, np.ndarray):
        finite = np.isfinite(obj)
        vmin = float(obj[finite].min()) if finite.any() else float("nan")
        vmax = float(obj[finite].max()) if finite.any() else float("nan")
        print(f"{pad}{name}: ndarray shape={obj.shape} dtype={obj.dtype} range=[{vmin:.4f}, {vmax:.4f}]")
    else:
        try:
            import torch
            if isinstance(obj, torch.Tensor):
                t = obj.detach().cpu()
                print(f"{pad}{name}: Tensor shape={tuple(t.shape)} dtype={t.dtype} range=[{t.min().item():.4f}, {t.max().item():.4f}]")
                return
        except ImportError:
            pass
        print(f"{pad}{name}: {type(obj).__name__} = {repr(obj)[:120]}")


pkl_path = sys.argv[1] if len(sys.argv) > 1 else r".\data\real_captured_data\0000.pkl"
with open(pkl_path, "rb") as f:
    data = pickle.load(f)

summarize(data)