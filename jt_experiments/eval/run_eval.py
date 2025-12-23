import argparse
from pathlib import Path
import numpy as np
import jittor as jt

from jt_experiments.utils.ckpt import load_ckpt
from jt_experiments.utils.exp import save_json
from jt_experiments.data.loader_np import load_tgbseq_numpy
from jt_experiments.data.indexer import EventIndexer
from jt_experiments.models import SeqEncoderTransformer, GraphEncoderMean, GatedFusion, DotLinkPredHead
from tgb_seq.LinkPred.evaluator import Evaluator

class EvalModel:
    def __init__(self, kind: str, num_nodes: int, args: dict):
        self.kind = kind
        self.args = args
        dim = int(args.get("dim", 128))
        n_layers = int(args.get("n_layers", 2))
        n_heads = int(args.get("n_heads", 4))
        self.seq_enc = None
        self.graph_enc = None
        self.fuse = None
        if kind == "seq":
            self.seq_enc = SeqEncoderTransformer(
                num_nodes=num_nodes,
                dim=dim,
                n_layers=n_layers,
                n_heads=n_heads,
                dropout=0.1,
                max_len=max(256, int(args.get("L", 32))),
            )
        elif kind == "graph":
            self.graph_enc = GraphEncoderMean(
                num_nodes=num_nodes,
                dim=dim,
                dropout=0.1,
            )
        elif kind == "dual":
            self.seq_enc = SeqEncoderTransformer(
                num_nodes=num_nodes,
                dim=dim,
                n_layers=n_layers,
                n_heads=n_heads,
                dropout=0.1,
                max_len=max(256, int(args.get("L", 32))),
            )
            self.graph_enc = GraphEncoderMean(
                num_nodes=num_nodes,
                dim=dim,
                dropout=0.1,
            )
            self.fuse = GatedFusion(dim=dim, dropout=0.1)
        else:
            raise ValueError(kind)
        self.head = DotLinkPredHead(num_nodes=num_nodes, dim=dim)

    def load_state_dict(self, state: dict):
        if self.kind == "seq":
            self.seq_enc.load_state_dict(state["seq"])
            self.head.load_state_dict(state["head"])
        elif self.kind == "graph":
            self.graph_enc.load_state_dict(state["graph"])
            self.head.load_state_dict(state["head"])
        elif self.kind == "dual":
            self.seq_enc.load_state_dict(state["seq"])
            self.graph_enc.load_state_dict(state["graph"])
            self.fuse.load_state_dict(state["fuse"])
            self.head.load_state_dict(state["head"])

    def eval(self):
        if self.seq_enc is not None:
            self.seq_enc.eval()
        if self.graph_enc is not None:
            self.graph_enc.eval()
        if self.fuse is not None:
            self.fuse.eval()
        self.head.eval()

def build_model(kind: str, num_nodes: int, args: dict) -> EvalModel:
    return EvalModel(kind, num_nodes, args)

@jt.no_grad()
def evaluate(model: EvalModel, ds, eval_idx: np.ndarray):
    test_events = np.where(ds.split == 2)[0]
    if ds.test_neg is None:
        raise RuntimeError("No official test negatives found.")
    rows = np.array([np.searchsorted(test_events, int(e)) for e in eval_idx], dtype=np.int32)
    eval_events = eval_idx
    if not np.all(test_events[rows] == eval_events):
        raise RuntimeError("Eval indices must correspond to test split rows.")
    eval_negs = ds.test_neg[rows].astype(np.int32)
    n_eval = eval_events.shape[0]
    L = int(model.args.get("L", 32))
    S = int(model.args.get("S", 20))
    neighbor_strategy = str(model.args.get("neighbor_strategy", "recent"))
    eval_seed = int(model.args.get("eval_seed", 12345))
    batch_size = int(model.args.get("batch_size", 256))
    indexer = EventIndexer.build(ds.src, ds.dst, ds.ts)
    jt.sync_all(True)
    rng = np.random.default_rng(eval_seed)
    ranks = []
    correct = 0
    evaluator = Evaluator()
    mrr_list_all = []
    for st in range(0, n_eval, batch_size):
        ed = min(st + batch_size, n_eval)
        eidx_batch = eval_events[st:ed]
        neg_batch = eval_negs[st:ed]
        B = eidx_batch.shape[0]
        pos_dst = ds.dst[eidx_batch].astype(np.int32)
        pos_j = jt.array(pos_dst, dtype=jt.int32)
        neg_j = jt.array(neg_batch, dtype=jt.int32)
        if model.kind == "seq":
            hist_dst = np.zeros((B, L), dtype=np.int32)
            hist_dt = np.zeros((B, L), dtype=np.float32)
            hist_mask = np.zeros((B, L), dtype=np.int8)
            for i, eidx in enumerate(eidx_batch.astype(int)):
                hd, hdt, hm = indexer.get_history_dst_dt(eidx, L)
                hist_dst[i], hist_dt[i], hist_mask[i] = hd, hdt, hm
            hdst = jt.array(hist_dst, dtype=jt.int32)
            hdt = jt.array(hist_dt, dtype=jt.float32)
            hmask = jt.array(hist_mask, dtype=jt.float32)
            h = model.seq_enc(hdst, hdt, hmask)
            pos_logits = model.head.score_pos(h, pos_j)
            neg_logits = model.head.score_neg(h, neg_j)
        elif model.kind == "graph":
            nbr_dst = np.zeros((B, S), dtype=np.int32)
            nbr_dt = np.zeros((B, S), dtype=np.float32)
            nbr_mask = np.zeros((B, S), dtype=np.int8)
            for i, eidx in enumerate(eidx_batch.astype(int)):
                nd, ndt, nm = indexer.sample_neighbors_dst_dt(eidx, S, strategy=neighbor_strategy, rng=rng)
                nbr_dst[i], nbr_dt[i], nbr_mask[i] = nd, ndt, nm
            ndst = jt.array(nbr_dst, dtype=jt.int32)
            ndt = jt.array(nbr_dt, dtype=jt.float32)
            nmask = jt.array(nbr_mask, dtype=jt.float32)
            g = model.graph_enc(ndst, ndt, nmask)
            pos_logits = model.head.score_pos(g, pos_j)
            neg_logits = model.head.score_neg(g, neg_j)
        else:
            hist_dst = np.zeros((B, L), dtype=np.int32)
            hist_dt = np.zeros((B, L), dtype=np.float32)
            hist_mask = np.zeros((B, L), dtype=np.int8)
            nbr_dst = np.zeros((B, S), dtype=np.int32)
            nbr_dt = np.zeros((B, S), dtype=np.float32)
            nbr_mask = np.zeros((B, S), dtype=np.int8)
            for i, eidx in enumerate(eidx_batch.astype(int)):
                hd, hdt, hm = indexer.get_history_dst_dt(eidx, L)
                hist_dst[i], hist_dt[i], hist_mask[i] = hd, hdt, hm
                nd, ndt, nm = indexer.sample_neighbors_dst_dt(eidx, S, strategy=neighbor_strategy, rng=rng)
                nbr_dst[i], nbr_dt[i], nbr_mask[i] = nd, ndt, nm
            hdst = jt.array(hist_dst, dtype=jt.int32)
            hdt = jt.array(hist_dt, dtype=jt.float32)
            hmask = jt.array(hist_mask, dtype=jt.float32)
            ndst = jt.array(nbr_dst, dtype=jt.int32)
            ndt = jt.array(nbr_dt, dtype=jt.float32)
            nmask = jt.array(nbr_mask, dtype=jt.float32)
            s = model.seq_enc(hdst, hdt, hmask)
            g = model.graph_enc(ndst, ndt, nmask)
            h = model.fuse(g, s)
            pos_logits = model.head.score_pos(h, pos_j)
            neg_logits = model.head.score_neg(h, neg_j)
        pos_np = pos_logits.numpy()
        neg_np = neg_logits.numpy()
        optimistic_rank = (neg_np > pos_np[:, None]).sum(axis=1)
        pessimistic_rank = (neg_np >= pos_np[:, None]).sum(axis=1)
        rank = 0.5 * (optimistic_rank + pessimistic_rank) + 1
        correct += int((pos_np > neg_np.max(axis=1)).sum())
        ranks.append(rank)
        mrr_list_all.append(evaluator.eval(pos_np, neg_np))
    ranks = np.concatenate(ranks, axis=0)
    mrr_list = np.concatenate(mrr_list_all, axis=0) if len(mrr_list_all) > 0 else np.zeros((0,), dtype=np.float32)
    mrr = float(mrr_list.mean()) if mrr_list.shape[0] > 0 else 0.0
    hit = float(correct / int(ranks.shape[0])) if int(ranks.shape[0]) > 0 else 0.0
    return {"mrr": mrr, "hit@1": hit, "n": int(ranks.shape[0])}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, required=True)
    ap.add_argument("--model", type=str, choices=["seq", "graph", "dual"], required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--eval_idx_path", type=str, required=True)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    ckpt = load_ckpt(args.ckpt)
    saved_args = ckpt.get("args", {})
    merged = dict(saved_args)
    merged.update(vars(args))
    repo_root = Path(".").resolve()
    ds = load_tgbseq_numpy(repo_root, args.dataset, force_sort_by_time=False)
    indexer = EventIndexer.build(ds.src, ds.dst, ds.ts)
    num_nodes = indexer.num_nodes
    model = build_model(args.model, num_nodes, merged)
    model.load_state_dict(ckpt["model"])
    model.eval()
    eval_idx = np.load(args.eval_idx_path).astype(np.int32)
    metrics = evaluate(model, ds, eval_idx=eval_idx)
    print(metrics)
    out_path = args.out or str(Path(args.ckpt).parent / "metrics.json")
    save_json(metrics, out_path)

if __name__ == "__main__":
    main()
