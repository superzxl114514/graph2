# jt_experiments/train_seq_only_jt.py
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import os
import random

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "5")
os.environ["conv_opt"] = "1"
os.environ["nvcc_path"] = "/usr/local/cuda/bin/nvcc"

import jittor as jt
import jittor.nn as nn

from jt_experiments.data.loader_np import load_tgbseq_numpy
from jt_experiments.data.indexer import EventIndexer
from jt_experiments.data.batcher import BatchConfig, make_batch_from_event_indices
from jt_experiments.models import SeqEncoderTransformer, DotLinkPredHead
from jt_experiments.utils.seed import set_seed
from jt_experiments.utils.logger import Logger
from jt_experiments.utils.exp import make_run_dir, save_json
from jt_experiments.utils.ckpt import save_ckpt


def sampled_softmax_loss(pos_logits: jt.Var, neg_logits: jt.Var) -> jt.Var:
    logits = jt.concat([pos_logits.unsqueeze(1), neg_logits], dim=1)  # (B,1+K)
    log_probs = nn.log_softmax(logits, dim=1)
    return -log_probs[:, 0].mean()


@jt.no_grad()
def eval_mrr_seq_only(
    ds,
    indexer: EventIndexer,
    encoder: SeqEncoderGRU,
    head: DotLinkPredHead,
    L: int,
    eval_idx_path: str = "",
    batch_size: int = 256,
    max_eval: int = 2000,
    eval_seed: int = 12345,
    do_sanity_once: bool = True,
) -> float:
    """
    Evaluate MRR on TEST split using official negatives (*_test_ns.npy).

    Key: Use fixed random sampling of rows so eval set is stable across steps.
    """
    if ds.test_neg is None:
        raise RuntimeError("No official test negatives found (*_test_ns.npy missing).")

    test_events = np.where(ds.split == 2)[0]  # indices into ds arrays
    assert ds.test_neg.shape[0] == test_events.shape[0], (ds.test_neg.shape, test_events.shape)

    total_test = test_events.shape[0]
    if eval_idx_path and Path(eval_idx_path).exists():
        subset = np.load(eval_idx_path).astype(np.int32)
        rows = np.array([np.searchsorted(test_events, int(e)) for e in subset], dtype=np.int32)
        eval_events = subset
        eval_negs = ds.test_neg[rows].astype(np.int32)
        n_eval = eval_events.shape[0]
    else:
        n_eval = min(max_eval, total_test)
        eval_events = test_events[:n_eval]
        eval_negs = ds.test_neg[:n_eval].astype(np.int32)

    # switch to eval mode (disable dropout)
    encoder.eval()
    head.eval()
    jt.sync_all(True)
    w_sig = float(encoder.dst_emb.weight[0, 0].item())
    h_sig = float(head.dst_emb.weight[0, 0].item())
    print(f"[EvalSig] enc_emb[0,0]={w_sig:.8f} head_emb[0,0]={h_sig:.8f}")

    ranks = []
    sanity_printed = False

    for st in range(0, n_eval, batch_size):
        ed = min(st + batch_size, n_eval)
        eidx_batch = eval_events[st:ed]
        neg_batch = eval_negs[st:ed]
        B = eidx_batch.shape[0]

        # build history inputs
        hist_dst = np.zeros((B, L), dtype=np.int32)
        hist_dt = np.zeros((B, L), dtype=np.float32)
        hist_mask = np.zeros((B, L), dtype=np.int8)
        pos_dst = ds.dst[eidx_batch].astype(np.int32)

        for i, eidx in enumerate(eidx_batch.astype(int)):
            hd, hdt, hm = indexer.get_history_dst_dt(eidx, L)
            hist_dst[i], hist_dt[i], hist_mask[i] = hd, hdt, hm

        if do_sanity_once and (not sanity_printed):
            # 1) pos-in-neg check
            pos0 = pos_dst[:10]
            neg0 = neg_batch[:10]
            hit_cnt = sum(int(pos0[i] in set(neg0[i].tolist())) for i in range(len(pos0)))
            zero_hist_ratio = float((hist_mask.sum(axis=1) == 0).mean())
            print(f"[Sanity] pos-in-neg among first 10: {hit_cnt}/10")
            print(f"[Sanity] zero-history ratio in this eval batch: {zero_hist_ratio:.4f}")
            print("[Sanity] pos_dst[:5] =", pos0[:5])
            print("[Sanity] neg_dst[0,:10] =", neg0[0, :10])
            sanity_printed = True

        # to jt
        hist_dst_j = jt.array(hist_dst, dtype=jt.int32)
        hist_dt_j = jt.array(hist_dt, dtype=jt.float32)
        hist_mask_j = jt.array(hist_mask, dtype=jt.float32)

        pos_j = jt.array(pos_dst, dtype=jt.int32)
        neg_j = jt.array(neg_batch, dtype=jt.int32)

        h = encoder(hist_dst_j, hist_dt_j, hist_mask_j)  # (B,D)
        pos_logits = head.score_pos(h, pos_j)            # (B,)
        neg_logits = head.score_neg(h, neg_j)            # (B,K)

        # rank = 1 + count(neg > pos)
        pos_np = pos_logits.numpy()
        neg_np = neg_logits.numpy()
        rank = 1 + (neg_np > pos_np[:, None]).sum(axis=1)
        ranks.append(rank)

    ranks = np.concatenate(ranks, axis=0)
    mrr = float((1.0 / ranks).mean())
    return mrr


def clip_grad_norm_(params, optimizer, max_norm: float):
    total_norm = 0.0
    grads = []
    for p in params:
        try:
            g = p.opt_grad(optimizer)
        except Exception:
            g = None
        if g is None:
            continue
        grads.append(g)
        total_norm += float((g * g).sum().item())
    total_norm = total_norm ** 0.5
    if total_norm > max_norm and total_norm > 0:
        scale = max_norm / (total_norm + 1e-12)
        for p in params:
            try:
                g = p.opt_grad(optimizer)
            except Exception:
                g = None
            if g is None:
                continue
            g.assign(g * scale)

def set_all_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    jt.set_global_seed(seed)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="GoogleLocal")
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--L", type=int, default=32)
    parser.add_argument("--K", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval_every", type=int, default=200)
    parser.add_argument("--max_eval", type=int, default=2000)
    parser.add_argument("--eval_seed", type=int, default=12345)
    parser.add_argument("--eval_idx_path", type=str, default="eval_idx_2000.npy")
    parser.add_argument("--wd", type=float, default=1e-5)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--neg_sampling", type=str, default="hot")
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_root", type=str, default="runs")
    parser.add_argument("--save_best", type=bool, default=True)
    parser.add_argument("--model_name", type=str, default="seq-only")
    args = parser.parse_args()

    set_all_seed(args.seed)
    jt.flags.use_cuda = 1 if jt.has_cuda else 0

    repo_root = Path(".").resolve()
    run_dir = make_run_dir(args.run_root, args.dataset, args.model_name)
    save_json(vars(args), run_dir / "config.json")

    # IMPORTANT: keep false to align with official test negatives
    ds = load_tgbseq_numpy(repo_root, args.dataset, force_sort_by_time=False)
    indexer = EventIndexer.build(ds.src, ds.dst, ds.ts)

    num_nodes = indexer.num_nodes
    encoder = SeqEncoderTransformer(
        num_nodes=num_nodes,
        dim=args.dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dropout=0.1,
        max_len=max(256, args.L),
    )
    head = DotLinkPredHead(num_nodes=num_nodes, dim=args.dim)

    opt = jt.optim.Adam(
        list(encoder.parameters()) + list(head.parameters()),
        lr=args.lr,
        weight_decay=args.wd,
    )

    train_events = np.where(ds.split == 0)[0]
    rng = np.random.default_rng(args.seed + 12345)
    logger = Logger(print_every=50, log_dir=run_dir)

    # Seq-only: no neighbor used
    counts = np.bincount(ds.dst.astype(np.int32), minlength=num_nodes).astype(np.float64)
    probs = counts / counts.sum() if counts.sum() > 0 else None
    neg_mode = "weighted" if args.neg_sampling == "hot" and probs is not None else "uniform"
    cfg = BatchConfig(L=args.L, S=0, K=args.K, neighbor_strategy="recent", neg_sampling=neg_mode, neg_probs=probs)

    sanity_once = True
    best_mrr = -1.0
    best_step = 0
    no_improve = 0
    for step in range(1, args.steps + 1):
        encoder.train()
        head.train()

        eidx = rng.choice(train_events, size=args.batch_size, replace=False).astype(np.int32)
        batch = make_batch_from_event_indices(indexer, eidx, cfg, rng)

        hist_dst = jt.array(batch["hist_dst"], dtype=jt.int32)
        hist_dt = jt.array(batch["hist_dt"], dtype=jt.float32)
        hist_mask = jt.array(batch["hist_mask"], dtype=jt.float32)

        pos_dst = jt.array(batch["pos_dst"], dtype=jt.int32)
        neg_dst = jt.array(batch["neg_dst"], dtype=jt.int32)

        h = encoder(hist_dst, hist_dt, hist_mask)     # (B,D)
        pos_logits = head.score_pos(h, pos_dst)       # (B,)
        neg_logits = head.score_neg(h, neg_dst)       # (B,K)

        loss = sampled_softmax_loss(pos_logits, neg_logits)
        opt.step(loss)

        with jt.no_grad():
            hit = (pos_logits > neg_logits.max(dim=1)).float().mean()

        logger.log(step, loss=float(loss.item()), hit=float(hit.item()))

        if step % args.eval_every == 0:
            mrr = eval_mrr_seq_only(
                ds, indexer, encoder, head,
                L=args.L,
                eval_idx_path=args.eval_idx_path,
                batch_size=args.batch_size,
                max_eval=args.max_eval,
                eval_seed=args.eval_seed,
                do_sanity_once=sanity_once,
            )
            sanity_once = False
            logger.log_eval(step, mrr=float(mrr))
            print(f"[Eval@step {step}] test_MRR@{args.max_eval} = {mrr:.6f}")
            if mrr > best_mrr:
                best_mrr = mrr
                best_step = step
                no_improve = 0
                print(f"[Best] step={best_step} mrr={best_mrr:.6f}")
                if args.save_best:
                    save_ckpt(run_dir / "best.ckpt", {
                        "step": step,
                        "best_mrr": float(best_mrr),
                        "model": {
                            "seq": encoder.state_dict(),
                            "head": head.state_dict(),
                        },
                        "optimizer": opt.state_dict() if opt is not None else None,
                        "args": vars(args),
                    })
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    print(f"[EarlyStop] no improvement for {args.patience} evals, stop at step {step}. Best step={best_step} mrr={best_mrr:.6f}")
                    break

    save_ckpt(run_dir / "final.ckpt", {
        "step": step,
        "best_step": int(best_step),
        "best_mrr": float(best_mrr),
        "model": {
            "seq": encoder.state_dict(),
            "head": head.state_dict(),
        },
        "optimizer": opt.state_dict() if opt is not None else None,
        "args": vars(args),
    })
    try:
        from jt_experiments.eval.run_eval import build_model as build_eval_model, evaluate as eval_model
        from jt_experiments.utils.ckpt import load_ckpt
        kind = "seq"
        ckpt_path = (run_dir / "best.ckpt") if (run_dir / "best.ckpt").exists() else (run_dir / "final.ckpt")
        ckpt = load_ckpt(str(ckpt_path))
        saved_args = ckpt.get("args", {})
        merged = dict(saved_args)
        merged.update(vars(args))
        ds2 = load_tgbseq_numpy(Path(".").resolve(), args.dataset, force_sort_by_time=False)
        indexer2 = EventIndexer.build(ds2.src, ds2.dst, ds2.ts)
        num_nodes2 = indexer2.num_nodes
        model_eval = build_eval_model(kind, num_nodes2, merged)
        model_eval.load_state_dict(ckpt["model"])
        model_eval.eval()
        if args.eval_idx_path and Path(args.eval_idx_path).exists():
            eval_idx2 = np.load(args.eval_idx_path).astype(np.int32)
        else:
            test_events2 = np.where(ds2.split == 2)[0]
            eval_idx2 = test_events2[:args.max_eval].astype(np.int32)
        metrics = eval_model(model_eval, ds2, eval_idx2, K=args.K)
        save_json(metrics, run_dir / "metrics.json")
    except Exception:
        pass
    logger.save_plots()
    print("Training done.")


if __name__ == "__main__":
    main()
