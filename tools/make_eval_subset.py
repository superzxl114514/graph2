import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from jt_experiments.data.loader_np import load_tgbseq_numpy

repo = Path(".").resolve()
ds = load_tgbseq_numpy(repo, "GoogleLocal", force_sort_by_time=False)
test_idx = np.where(ds.split == 2)[0]
rng = np.random.default_rng(12345)
subset = rng.choice(test_idx, size=2000, replace=False)
subset.sort()
out = repo / "processed_data" / "GoogleLocal" / "eval_idx_2000.npy"
out.parent.mkdir(parents=True, exist_ok=True)
np.save(out, subset)
print("saved", out, subset.shape)
