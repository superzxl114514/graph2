# train_jt.py
import numpy as np
import jittor as jt
import jittor.nn as nn

from utils.seed import set_seed
from utils.logger import Logger


class DummyDotModel(nn.Module):
    """
    输入：src_id (B,)
    输出：h (B, D)
    再与 dst embedding 做 dot，形成 logits
    """
    def __init__(self, num_nodes: int, dim: int):
        super().__init__()
        self.src_emb = nn.Embedding(num_nodes, dim)
        self.dst_emb = nn.Embedding(num_nodes, dim)
        self.proj = nn.Linear(dim, dim)  # 让模型更有学习空间

    def execute(self, src_ids: jt.Var):
        # src_ids: (B,)
        h = self.src_emb(src_ids)          # (B, D)
        h = self.proj(h)                   # (B, D)
        h = nn.relu(h)
        return h

    def score(self, h: jt.Var, dst_ids: jt.Var):
        """
        h: (B, D)
        dst_ids: (B,) 或 (B, K)
        return logits: (B,) 或 (B, K)
        """
        e = self.dst_emb(dst_ids)  # (B, D) or (B, K, D)
        if len(e.shape) == 2:
            # (B, D)
            return (h * e).sum(dim=1)  # (B,)
        else:
            # (B, K, D)
            # h -> (B, 1, D) broadcast
            return (h.unsqueeze(1) * e).sum(dim=2)  # (B, K)


def sampled_softmax_loss(pos_logits: jt.Var, neg_logits: jt.Var):
    """
    InfoNCE / sampled softmax:
      loss = -log( exp(pos) / (exp(pos) + sum exp(neg)) )
    pos_logits: (B,)
    neg_logits: (B, K)
    """
    # (B, 1+K)
    logits = jt.concat([pos_logits.unsqueeze(1), neg_logits], dim=1)
    # 稳定写法：log_softmax 后取第一列
    log_probs = nn.log_softmax(logits, dim=1)
    loss = -log_probs[:, 0].mean()
    return loss


def make_dummy_batch(batch_size: int, num_nodes: int, num_negs: int):
    """
    造一个“可学习”的任务：
    - 给每个 src 随机一个 pos_dst（但让它与 src 有稳定关系：pos = (src + offset) % num_nodes）
    - neg 随机采样但避免撞上 pos
    """
    src = np.random.randint(0, num_nodes, size=(batch_size,), dtype=np.int32)
    offset = 7  # 固定偏移，保证有规律可学
    pos = (src + offset) % num_nodes

    neg = np.random.randint(0, num_nodes, size=(batch_size, num_negs), dtype=np.int32)
    # 避免 neg == pos（简单处理：相等就加 1）
    for i in range(batch_size):
        mask = (neg[i] == pos[i])
        neg[i, mask] = (neg[i, mask] + 1) % num_nodes

    return src, pos, neg


def main():
    set_seed(42)

    # 你可以改这些超参
    use_cuda = jt.has_cuda
    jt.flags.use_cuda = 1 if use_cuda else 0

    num_nodes = 5000
    dim = 128
    batch_size = 256
    num_negs = 50
    lr = 1e-3
    steps = 600

    model = DummyDotModel(num_nodes=num_nodes, dim=dim)
    optimizer = jt.optim.Adam(model.parameters(), lr=lr)

    logger = Logger(print_every=20)

    for step in range(1, steps + 1):
        src_np, pos_np, neg_np = make_dummy_batch(batch_size, num_nodes, num_negs)

        # 关键：embedding index 必须 int32 / int64
        src = jt.array(src_np, dtype=jt.int32)
        pos = jt.array(pos_np, dtype=jt.int32)
        neg = jt.array(neg_np, dtype=jt.int32)

        h = model(src)                       # (B, D)
        pos_logits = model.score(h, pos)     # (B,)
        neg_logits = model.score(h, neg)     # (B, K)

        loss = sampled_softmax_loss(pos_logits, neg_logits)

        optimizer.step(loss)

        # 一个简单的“top-1 命中率”：pos 的 logit 是否 > 所有 neg
        with jt.no_grad():
            hit = (pos_logits > neg_logits.max(dim=1)).float().mean()

        logger.log(step, loss=float(loss.item()), hit=float(hit.item()))

    print("Done.")


if __name__ == "__main__":
    main()
