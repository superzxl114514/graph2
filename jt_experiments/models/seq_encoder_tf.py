# jt_experiments/models/seq_encoder_tf.py
from __future__ import annotations
import jittor as jt
import jittor.nn as nn


class TimeMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(1, dim)
        self.fc2 = nn.Linear(dim, dim)

    def execute(self, dt: jt.Var):
        x = dt.unsqueeze(-1)      # (B,L,1)
        x = nn.relu(self.fc1(x))  # (B,L,D)
        x = self.fc2(x)           # (B,L,D)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.ffn1 = nn.Linear(dim, 4 * dim)
        self.ffn2 = nn.Linear(4 * dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def _mhsa(self, x: jt.Var, mask: jt.Var):
        B, L, D = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        scores = jt.matmul(q, k.permute(0, 1, 3, 2)) * (self.head_dim ** -0.5)
        key_mask = mask.unsqueeze(1).unsqueeze(1)
        scores = scores + (1.0 - key_mask) * (-1e9)
        attn = nn.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = jt.matmul(attn, v)
        out = out.permute(0, 2, 1, 3).reshape(B, L, D)
        out = self.o_proj(out)
        return out

    def execute(self, x: jt.Var, mask: jt.Var):
        y = x + self.dropout(self._mhsa(x, mask))
        y = self.ln1(y)
        z = y + self.dropout(self.ffn2(nn.relu(self.ffn1(y))))
        z = self.ln2(z)
        return z


class SeqEncoderTransformer(nn.Module):
    """
    hist_dst:  (B,L) int32
    hist_dt:   (B,L) float32
    hist_mask: (B,L) float32/0-1
    return s:  (B,D)
    """
    def __init__(
        self,
        num_nodes: int,
        dim: int,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
        max_len: int = 256,
    ):
        super().__init__()
        self.dim = dim
        self.dst_emb = nn.Embedding(num_nodes, dim)
        self.time_enc = TimeMLP(dim)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([TransformerBlock(dim, n_heads, dropout) for _ in range(n_layers)])

    def execute(self, hist_dst: jt.Var, hist_dt: jt.Var, hist_mask: jt.Var):
        B, L = hist_dst.shape[0], hist_dst.shape[1]

        tok = self.dst_emb(hist_dst) + self.time_enc(hist_dt)  # (B,L,D)
        pos = jt.arange(L).unsqueeze(0).repeat(B, 1)          # (B,L)
        tok = tok + self.pos_emb(pos)
        tok = self.dropout(tok)

        m = hist_mask
        for blk in self.blocks:
            tok = blk(tok, m)
        out = tok * m.unsqueeze(-1)
        denom = jt.maximum(m.sum(dim=1), 1.0).unsqueeze(-1)
        s = out.sum(dim=1) / denom
        return s
