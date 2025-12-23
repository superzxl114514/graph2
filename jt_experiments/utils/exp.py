import os, json, time
from pathlib import Path

def make_run_dir(root="runs", dataset="GoogleLocal", model="dual"):
    ts = time.strftime("%Y%m%d-%H%M%S")
    run_dir = Path(root) / dataset / model / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir

def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, sort_keys=True)

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def to_builtin(x):
    try:
        import numpy as np
        if isinstance(x, (np.integer, np.floating)):
            return x.item()
    except Exception:
        pass
    return x

