"""Experiment 31 trainer: runs either Dense Transformer (Part 31A) or 4-expert top-2 Sparse MoE
Transformer (Part 31B) using the exact DM-4 data/eval/optimizer pipeline.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from model import Transformer, ffn_hidden
from moe_model import MoETransformer
from train import CTX, REF_V, VOCAB, ChunkShuffled, Split, Stream, doc_order, evaluate, log, loss_fn, prefetch


def run(a: argparse.Namespace) -> None:
    root = a.root.resolve()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_p = out / "result.json"
    if res_p.exists():
        log("already complete:", res_p)
        return

    V = VOCAB[a.vocab_name]
    tied = a.tie == "tied"
    bpt = json.loads((root / "data" / "bpt.json").read_text())
    bpt_ref = bpt["neox"]["train_first"]["bytes_per_token"]

    torch.manual_seed(a.seed)
    if a.arch == "moe":
        model = MoETransformer(a.width, a.depth, V, tied, n_experts=4, top_k=2).to(dev)
    else:
        model = Transformer(a.width, a.depth, V, tied).to(dev)
    counts = model.counts()

    # Exact byte budget: D_bytes = d_mult * N_nonemb_dense * bpt_ref
    n_nonemb_dense = a.depth * (4 * a.width ** 2 + 3 * a.width * ffn_hidden(a.width))
    D_bytes = a.d_mult * n_nonemb_dense * bpt_ref
    warmup_tokens = int(0.05 * a.d_mult * n_nonemb_dense)

    train_sp = Split(root, a.vocab_name, "train")
    order = doc_order(train_sp, a.seed)
    stream = Stream(train_sp, order)
    tok_per_step = a.bs * CTX
    W = max(1, warmup_tokens // tok_per_step)
    total = math.ceil(stream.pos_for_bytes(D_bytes) / tok_per_step)
    batches = ChunkShuffled(stream, a.bs, 1024, a.seed)

    params = list(model.parameters())
    opt = torch.optim.AdamW(
        params, lr=a.lr, betas=(0.9, a.beta2), eps=1e-8, weight_decay=1e-4 / a.lr, fused=dev.type == "cuda"
    )

    val_sp = Split(root, a.vocab_name, "val")
    val_stream = np.concatenate([val_sp.doc(g) for g in range(len(val_sp.lens))])
    ref_val = Split(root, "neox", "val")
    n_ref_val, val_bytes = int(ref_val.lens.sum()), int(val_sp.bytes.sum())

    micro = a.micro_bs
    t0_all = time.time()
    for s, xb in prefetch(batches, a.bs, 0, total):
        lr_cur = a.lr * (s + 1) / W if s < W else a.lr
        for g in opt.param_groups:
            g["lr"] = lr_cur
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        n_micro, ce_sum = a.bs // micro, 0.0
        for m in range(n_micro):
            x = xb[m * micro:(m + 1) * micro].to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = model(x[:, :-1])
            loss, ce = loss_fn(logits, x[:, 1:])
            if a.arch == "moe":
                loss = loss + 0.01 * model.aux_loss()
            (loss / n_micro).backward()
            ce_sum += float(ce.detach())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if dev.type == "cuda" and (s == 0 or (s + 1) % 200 == 0 or (s + 1) == total):
            torch.cuda.synchronize()
            log(f"{a.arch} step {s + 1}/{total} lr {lr_cur:.3g} ce {ce_sum / n_micro:.4f} {time.time() - t0:.3f}s")
        if not math.isfinite(ce_sum):
            raise SystemExit(f"non-finite loss at step {s + 1}")

    e = evaluate(model, val_stream, n_ref_val, val_bytes, dev, micro)
    e.update(kind="const", step=total, tokens=total * tok_per_step, bytes=stream.bytes_at(total * tok_per_step))
    res = dict(
        meta=dict(
            args={k: str(v) for k, v in vars(a).items()},
            arch=a.arch,
            V=V,
            tied=tied,
            **counts,
            N_nonemb_dense=n_nonemb_dense,
            d_mult=a.d_mult,
            bpt_ref=bpt_ref,
            D_bytes=D_bytes,
            total_steps=total,
            warmup_steps=W,
            device=torch.cuda.get_device_name() if dev.type == "cuda" else "cpu",
            wall_s=time.time() - t0_all,
        ),
        evals=[e],
    )
    res_p.write_text(json.dumps(res, indent=1))
    log("done", res_p, f"y={e['y']:.4f}", f"wall={res['meta']['wall_s']:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", choices=["dense", "moe"], required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--depth", type=int, required=True)
    ap.add_argument("--vocab-name", choices=list(VOCAB), required=True)
    ap.add_argument("--tie", choices=["tied", "untied"], required=True)
    ap.add_argument("--d-mult", type=float, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--bs", type=int, required=True)
    ap.add_argument("--beta2", type=float, default=0.99)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--micro-bs", type=int, default=2)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
