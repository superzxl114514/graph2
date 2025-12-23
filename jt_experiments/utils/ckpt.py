from pathlib import Path
import jittor as jt

def save_ckpt(path, state: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    jt.save(state, str(path))

def load_ckpt(path):
    return jt.load(str(path))

