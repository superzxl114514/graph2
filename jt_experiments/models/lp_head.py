# jt_experiments/models/lp_head.py
from __future__ import annotations
import jittor as jt
import jittor.nn as nn


class DotLinkPredHead(nn.Module):
    """
    给定 node state h (B,D) 和 dst embedding，做 dot scoring
    """
    def __init__(self, num_nodes: int, dim: int):
        super().__init__()
        self.dst_emb = nn.Embedding(num_nodes, dim)

    def score_pos(self, h: jt.Var, pos_dst: jt.Var):
        e = self.dst_emb(pos_dst)       # (B,D)
        return (h * e).sum(dim=1)       # (B,)

    def score_neg(self, h: jt.Var, neg_dst: jt.Var):
        e = self.dst_emb(neg_dst)       # (B,K,D)
        return (h.unsqueeze(1) * e).sum(dim=2)  # (B,K)
