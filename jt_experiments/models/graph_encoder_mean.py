from __future__ import annotations
import jittor as jt
import jittor.nn as nn


class TimeMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(1, dim)
        self.fc2 = nn.Linear(dim, dim)

    def execute(self, dt: jt.Var):
        x = dt.unsqueeze(-1)
        x = nn.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class GraphEncoderMean(nn.Module):
    def __init__(self, num_nodes: int, dim: int, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.dst_emb = nn.Embedding(num_nodes, dim)
        self.time_enc = TimeMLP(dim)
        self.dropout = nn.Dropout(dropout)

    def execute(self, nbr_dst: jt.Var, nbr_dt: jt.Var, nbr_mask: jt.Var):
        x = self.dst_emb(nbr_dst) + self.time_enc(nbr_dt)
        x = self.dropout(x)
        m = nbr_mask.unsqueeze(-1)
        x = x * m
        denom = jt.maximum(nbr_mask.sum(dim=1), 1.0).unsqueeze(-1)
        g = x.sum(dim=1) / denom
        return g

