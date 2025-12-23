import time
from pathlib import Path
from typing import Optional, Union

class Logger:
    def __init__(self, print_every: int = 20, log_dir: Optional[Union[str, Path]] = None):
        self.print_every = print_every
        self.t0 = time.time()
        self.last_t = self.t0
        self.log_dir = Path(log_dir) if log_dir else None
        self.train_csv_path = (self.log_dir / "train_metrics.csv") if self.log_dir else None
        self.eval_csv_path = (self.log_dir / "eval_metrics.csv") if self.log_dir else None
        if self.train_csv_path:
            self.train_csv_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.train_csv_path, "w", encoding="utf-8") as f:
                f.write("step,dt,loss,hit\n")
        if self.eval_csv_path:
            with open(self.eval_csv_path, "w", encoding="utf-8") as f:
                f.write("step,mrr\n")

    def log(self, step: int, **metrics):
        if step % self.print_every != 0:
            return
        now = time.time()
        dt = now - self.last_t
        self.last_t = now
        msg = f"[step {step:05d}] dt={dt:.3f}s"
        for k, v in metrics.items():
            if isinstance(v, float):
                msg += f" | {k}={v:.6f}"
            else:
                msg += f" | {k}={v}"
        print(msg)
        if self.train_csv_path:
            loss_val = metrics.get("loss", "")
            hit_val = metrics.get("hit", "")
            with open(self.train_csv_path, "a", encoding="utf-8") as f:
                f.write(f"{step},{dt:.6f},{loss_val},{hit_val}\n")

    def log_eval(self, step: int, mrr: float):
        if self.eval_csv_path:
            with open(self.eval_csv_path, "a", encoding="utf-8") as f:
                f.write(f"{step},{mrr:.6f}\n")

    def save_plots(self):
        if not self.log_dir:
            return
        try:
            import pandas as pd
            import matplotlib.pyplot as plt
            plt.switch_backend("agg")
            has_train = self.train_csv_path and self.train_csv_path.exists()
            has_eval = self.eval_csv_path and self.eval_csv_path.exists()
            if not (has_train or has_eval):
                return
            ncols = 2 if (has_train and has_eval) else 1
            fig, axs = plt.subplots(1, ncols, figsize=(6 * ncols, 4))
            if ncols == 1:
                axs = [axs]
            if has_train:
                df_tr = pd.read_csv(self.train_csv_path)
                axs[0].plot(df_tr["step"], df_tr["hit"], color="tab:blue")
                axs[0].set_title("Train Hit")
                axs[0].set_xlabel("step")
                axs[0].set_ylabel("hit")
                axs[0].grid(True, alpha=0.3)
            if has_eval:
                df_ev = pd.read_csv(self.eval_csv_path)
                ax = axs[1] if has_train else axs[0]
                ax.plot(df_ev["step"], df_ev["mrr"], color="tab:orange")
                ax.set_title("Eval MRR")
                ax.set_xlabel("step")
                ax.set_ylabel("mrr")
                ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(self.log_dir / "mrr_hit.png", dpi=300, bbox_inches="tight")
            plt.close(fig)
        except Exception:
            pass
