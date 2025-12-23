# jt_experiments/models/seq_encoder_gru.py
from __future__ import annotations
import jittor as jt
import jittor.nn as nn


class TimeMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(1, dim)
        self.fc2 = nn.Linear(dim, dim)

    def execute(self, dt: jt.Var):
        x = dt.unsqueeze(-1)          # (B, L, 1)
        x = nn.relu(self.fc1(x))      # (B, L, D)
        x = self.fc2(x)               # (B, L, D)
        return x


class SeqEncoderGRU(nn.Module):
    def __init__(self, num_nodes: int, dim: int, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.dst_emb = nn.Embedding(num_nodes, dim)
        self.time_enc = TimeMLP(dim)
        self.gru = nn.GRU(input_size=dim, hidden_size=dim, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def execute(self, hist_dst: jt.Var, hist_dt: jt.Var, hist_mask: jt.Var):
        # hist_dst: (B, L)
        e = self.dst_emb(hist_dst)     # (B, L, D)
        t = self.time_enc(hist_dt)     # (B, L, D)
        x = self.dropout(e + t)        # (B, L, D)

        out, _ = self.gru(x)           # maybe (B,L,D) or (L,B,D)

        # ---- normalize out to (B, L, D) ----
        B, L = hist_dst.shape[0], hist_dst.shape[1]
        if out.shape[0] == L and out.shape[1] == B:
            # (L, B, D) -> (B, L, D)
            out = out.transpose(0, 1)

        # ---- masked mean pooling on dim=1 (L) ----
        m = hist_mask.float().unsqueeze(-1)   # (B, L, 1)
        out = out * m
        denom = jt.maximum(m.sum(dim=1), 1.0) # (B, 1)
        s = out.sum(dim=1) / denom            # (B, D)
        return s
