from __future__ import annotations
import jittor as jt
import jittor.nn as nn


class GatedFusion(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc = nn.Linear(2 * dim, dim)
        self.dropout = nn.Dropout(dropout)

    def execute(self, g: jt.Var, s: jt.Var):
        x = jt.concat([g, s], dim=1)
        z = jt.sigmoid(self.fc(self.dropout(x)))
        h = z * g + (1.0 - z) * s
        return h
