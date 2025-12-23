# utils/seed.py
import os
import random
import numpy as np
import jittor as jt

def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility.
    Note: exact determinism on GPU may still vary a bit.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    jt.set_global_seed(seed)
    # Optional: make Jittor use a fixed number of threads for stability
    # jt.flags.use_cuda = 1  # if you want GPU; otherwise remove