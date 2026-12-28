"""Experiment 34 GPU Trainer:
- Part 34A: Multi-width, multi-seed data-repetition arm at IDENTICAL (steps, bs, lr) per width
  (4 widths x 3 arms {A_short_1x, B_rep_3x, C_fresh_1x} x 5 seeds = 60 runs).
- Part 34B: Smooth constant-aspect-ratio Non-Attention Gated Multi-Scale Causal-Conv Net
  (5 widths x {tied, untied} x 3 seeds = 30 runs, matched D/N0=20, constant S=2048).

Supports multi-GPU atomic job claiming via mkdir claims/ on DFS.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

V_BPE8K = 8192


def ffn_hidden_smooth(w: int) -> int:
    """Multiple-of-32 SwiGLU hidden size with smooth constant aspect ratio h/w in [2.50, 2.75]."""
    return 32 * max(1, int(round((8.0 * w / 3.0) / 32.0)))


class RMSNorm(nn.Module):
    def __init__(self, w: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(w))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, w: int):
        super().__init__()
        h = ffn_hidden_smooth(w)
        self.w1 = nn.Linear(w, h, bias=False)
        self.w2 = nn.Linear(w, h, bias=False)
        self.w3 = nn.Linear(h, w, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class CausalSelfAttn(nn.Module):
    def __init__(self, w: int):
        super().__init__()
        self.nh = max(2, w // 32)
        self.hd = w // self.nh
        self.qkv = nn.Linear(w, 3 * w, bias=False)
        self.proj = nn.Linear(w, w, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.nh, self.hd).transpose(1, 2)
        k = k.view(B, T, self.nh, self.hd).transpose(1, 2)
        v = v.view(B, T, self.nh, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class DenseBlock(nn.Module):
    def __init__(self, w: int):
        super().__init__()
        self.n1 = RMSNorm(w)
        self.attn = CausalSelfAttn(w)
        self.n2 = RMSNorm(w)
        self.ffn = SwiGLU(w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.n1(x))
        return x + self.ffn(self.n2(x))


class GatedMultiScaleCausalConvMixer(nn.Module):
    def __init__(self, w: int):
        super().__init__()
        self.in_proj = nn.Linear(w, 2 * w, bias=False)
        self.conv_short = nn.Conv1d(w, w, kernel_size=7, groups=w, bias=False)
        self.conv_mid = nn.Conv1d(w, w, kernel_size=7, dilation=4, groups=w, bias=False)
        self.conv_long = nn.Conv1d(w, w, kernel_size=7, dilation=16, groups=w, bias=False)
        self.mix_proj = nn.Linear(w, w, bias=False)
        self.out_proj = nn.Linear(w, w, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        vg = self.in_proj(x)
        v, g = vg.chunk(2, dim=-1)
        vt = v.transpose(1, 2)
        c1 = self.conv_short(F.pad(vt, (6, 0)))
        c2 = self.conv_mid(F.pad(vt, (24, 0)))
        c3 = self.conv_long(F.pad(vt, (96, 0)))
        m = (c1 + c2 + c3).transpose(1, 2) / math.sqrt(3.0)
        return self.out_proj(F.silu(g) * self.mix_proj(m))


class CausalConvBlock(nn.Module):
    def __init__(self, w: int):
        super().__init__()
        self.n1 = RMSNorm(w)
        self.mixer = GatedMultiScaleCausalConvMixer(w)
        self.n2 = RMSNorm(w)
        self.ffn = SwiGLU(w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.n1(x))
        return x + self.ffn(self.n2(x))


class LanguageModel(nn.Module):
    def __init__(self, arch: str, w: int, d: int, V: int, tied: bool = True):
        super().__init__()
        self.arch, self.w, self.d, self.V, self.tied = arch, w, d, V, tied
        self.emb = nn.Embedding(V, w)
        blk = DenseBlock if arch == "dense" else CausalConvBlock
        self.blocks = nn.ModuleList([blk(w) for _ in range(d)])
        self.norm = RMSNorm(w)
        self.head = nn.Linear(w, V, bias=False)
        if tied:
            self.head.weight = self.emb.weight
        self.apply(self._init_weights)
        if tied:
            self.head.weight = self.emb.weight

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding, nn.Conv1d)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))

    def counts(self) -> dict[str, int]:
        n_emb = self.V * self.w * (1 if self.tied else 2)
        n_nonemb = sum(
            p.numel()
            for name, p in self.named_parameters()
            if not name.startswith("emb.")
            and not name.startswith("head.")
            and "norm" not in name
            and ".n1." not in name
            and ".n2." not in name
        )
        return dict(N_nonemb=int(n_nonemb), N_emb=int(n_emb))


class ShardedTokenPool:
    """Concatenated read-only view across all bpe8k train shards (no multi-GB copy)."""

    def __init__(self, shard_paths: list[Path]):
        self.mmaps = [np.memmap(p, dtype=np.uint16, mode="r") for p in shard_paths]
        self.lens = np.array([len(m) for m in self.mmaps], dtype=np.int64)
        self.cum = np.cumsum(self.lens)
        self.total = int(self.cum[-1])

    def get_window(self, start: int, length: int) -> np.ndarray:
        s_idx = int(np.searchsorted(self.cum, start, side="right"))
        offset = start - (int(self.cum[s_idx - 1]) if s_idx > 0 else 0)
        mm = self.mmaps[s_idx]
        if offset + length <= len(mm):
            return np.asarray(mm[offset : offset + length], dtype=np.int64)
        out = np.empty(length, dtype=np.int64)
        pos = 0
        while pos < length:
            take = min(length - pos, len(self.mmaps[s_idx]) - offset)
            out[pos : pos + take] = self.mmaps[s_idx][offset : offset + take]
            pos += take
            s_idx += 1
            offset = 0
        return out

    def get_batch_from_window_ids(self, win_ids: np.ndarray, ctx: int) -> np.ndarray:
        stride = ctx
        batch = np.empty((len(win_ids), ctx + 1), dtype=np.int64)
        for i, wid in enumerate(win_ids):
            batch[i] = self.get_window(int(wid) * stride, ctx + 1)
        return batch


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_toks: np.ndarray,
    bpt_scale: float,
    ctx: int,
    dev: torch.device,
    n_batches: int = 80,
    bs: int = 16,
) -> float:
    model.eval()
    losses = []
    stride = bs * (ctx + 1)
    max_b = min(n_batches, len(val_toks) // stride)
    for b in range(max_b):
        s = b * stride
        chunk = np.asarray(val_toks[s : s + stride], dtype=np.int64).reshape(bs, ctx + 1)
        x = torch.from_numpy(chunk[:, :-1]).to(dev, non_blocking=True)
        y = torch.from_numpy(chunk[:, 1:]).to(dev, non_blocking=True)
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16):
            logits = model(x)
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        losses.append(float(ce.item()))
    model.train()
    return float(np.mean(losses) * bpt_scale)


def build_jobs() -> list[dict]:
    jobs = []
    # --- Part 34A: 4 widths x 3 matched-(bs, lr) arms x 5 seeds = 60 runs ---
    # Exact constant aspect ratio d = w // 32, smooth h, ctx=512
    # Arm A_short_1x: U = 12*N0 (1 epoch), S = S0
    # Arm B_rep_3x:   U = 12*N0 (EXACT same pool repeated 3 epochs), S = 3*S0, IDENTICAL bs & lr
    # Arm C_fresh_1x: U = 36*N0 (1 epoch, 0 repetition), S = 3*S0, IDENTICAL bs & lr
    widths_34a = [
        (96, 3, 12, 0.0068),
        (128, 4, 24, 0.0060),
        (160, 5, 32, 0.0054),
        (192, 6, 48, 0.0049),
    ]
    ctx_a = 512
    for w, d, bs, lr in widths_34a:
        m = LanguageModel("dense", w, d, V_BPE8K, tied=False)
        n0 = m.counts()["N_nonemb"]
        s0 = max(600, int(round((12.0 * n0) / (bs * ctx_a))))
        s3 = 3 * s0
        n_win_12 = s0 * bs
        n_win_36 = s3 * bs
        for seed in range(5):
            for arm, steps, n_unique_win, epochs in [
                ("A_short_1x", s0, n_win_12, 1),
                ("B_rep_3x", s3, n_win_12, 3),
                ("C_fresh_1x", s3, n_win_36, 1),
            ]:
                jobs.append(dict(
                    job_id=f"p34a_w{w}_{arm}_s{seed}",
                    part="34A",
                    arm=arm,
                    arch="dense",
                    w=w,
                    d=d,
                    h=ffn_hidden_smooth(w),
                    tie="untied",
                    ctx=ctx_a,
                    steps=steps,
                    bs=bs,
                    lr=lr,
                    n_unique_windows=n_unique_win,
                    epochs=epochs,
                    seed=seed,
                ))

    # --- Part 34B: 5 smooth widths x {tied, untied} x 3 seeds = 30 runs (Causal-Conv) ---
    # Matched D/N_nonemb = 20 AND constant steps S = 2048 across ALL 5 widths (ctx=256)
    widths_34b = [
        (96, 3, 0.0068),
        (128, 4, 0.0060),
        (160, 5, 0.0054),
        (192, 6, 0.0049),
        (224, 7, 0.0045),
    ]
    ctx_b = 256
    steps_b = 2048
    for w, d, lr in widths_34b:
        m = LanguageModel("causal_conv", w, d, V_BPE8K, tied=True)
        n0 = m.counts()["N_nonemb"]
        bs = max(4, int(round((20.0 * n0) / (steps_b * ctx_b))))
        n_win = steps_b * bs
        for tie in ("tied", "untied"):
            for seed in range(3):
                jobs.append(dict(
                    job_id=f"p34b_conv_w{w}_{tie}_s{seed}",
                    part="34B",
                    arm=tie,
                    arch="causal_conv",
                    w=w,
                    d=d,
                    h=ffn_hidden_smooth(w),
                    tie=tie,
                    ctx=ctx_b,
                    steps=steps_b,
                    bs=bs,
                    lr=lr,
                    n_unique_windows=n_win,
                    epochs=1,
                    seed=seed,
                ))

    rng = random.Random(20261228)
    rng.shuffle(jobs)
    return jobs


def choose_micro_bs(bs: int, max_micro: int) -> int:
    for m in range(min(bs, max_micro), 0, -1):
        if bs % m == 0:
            return m
    return 1


def run_job(
    job: dict,
    pool: ShardedTokenPool,
    val_toks: np.ndarray,
    bpt_scale: float,
    out_dir: Path,
    dev: torch.device,
) -> None:
    res_p = out_dir / "result.json"
    if res_p.exists():
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(job["seed"] + 1000)
    np.random.seed(job["seed"] + 1000)
    tied = job["tie"] == "tied"
    model = LanguageModel(job["arch"], job["w"], job["d"], V_BPE8K, tied=tied).to(dev)
    counts = model.counts()

    ctx = int(job["ctx"])
    steps = int(job["steps"])
    bs = int(job["bs"])
    lr = float(job["lr"])
    n_unique_win = int(job["n_unique_windows"])
    epochs = int(job["epochs"])
    assert steps * bs == n_unique_win * epochs

    # Deterministic unique window pool per (width, seed):
    # Crucial: A_short_1x and B_rep_3x share the EXACT first n_win_12 windows for a given (w, seed),
    # and C_fresh_1x extends that exact same shuffled sequence to n_win_36 windows!
    max_windows = (pool.total - (ctx + 1)) // ctx
    assert n_unique_win <= max_windows, f"Need {n_unique_win} windows, pool has {max_windows}"
    pool_rng = np.random.default_rng(20260000 + job["seed"] * 1009 + job["w"])
    # Shared prefix across A_short_1x, B_rep_3x, and C_fresh_1x for exact paired variance reduction
    perm_base = pool_rng.permutation(max_windows)[:n_unique_win]

    # Build step-by-step window schedule across epochs
    win_schedule_list = []
    for ep in range(epochs):
        if ep == 0:
            win_schedule_list.append(perm_base)
        else:
            ep_rng = np.random.default_rng(30300000 + job["seed"] * 1009 + job["w"] * 17 + ep)
            win_schedule_list.append(ep_rng.permutation(perm_base))
    win_schedule = np.concatenate(win_schedule_list)
    assert len(win_schedule) == steps * bs

    max_micro = 32 if ctx == 256 else 16
    if job["w"] >= 192:
        max_micro = 24 if ctx == 256 else 12

    warmup = min(100, max(10, int(round(0.05 * steps))))
    cool_steps = max(1, int(round(0.15 * steps)))
    cool_start = steps - cool_steps

    # Porian / OpenLM independent weight decay 1e-4 per step at peak LR + z-loss 1e-4
    wd = 1e-4 / lr
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=wd)

    t0 = time.time()
    val_const_pre_cool = None
    for step in range(steps):
        if step < warmup:
            lr_cur = lr * (step + 1) / warmup
        elif step >= cool_start:
            frac = (steps - step) / float(cool_steps)
            lr_cur = lr * max(0.0, frac)
        else:
            lr_cur = lr
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        if step == cool_start:
            val_const_pre_cool = evaluate_val(model, val_toks, bpt_scale, ctx, dev)

        opt.zero_grad(set_to_none=True)
        wids = win_schedule[step * bs : (step + 1) * bs]
        ce_sum = 0.0
        for s_i in range(0, bs, max_micro):
            sub_wids = wids[s_i : s_i + max_micro]
            w_frac = float(len(sub_wids)) / float(bs)
            batch = pool.get_batch_from_window_ids(sub_wids, ctx)
            x = torch.from_numpy(batch[:, :-1]).to(dev, non_blocking=True)
            y = torch.from_numpy(batch[:, 1:]).to(dev, non_blocking=True)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16):
                logits = model(x)
                flat_logits = logits.reshape(-1, V_BPE8K)
                ce = F.cross_entropy(flat_logits, y.reshape(-1))
                # z-loss 1e-4 for numerical stability (Porian / OpenLM)
                lse = torch.logsumexp(flat_logits.float(), dim=-1)
                loss = ce + 1e-4 * (lse * lse).mean()
            (loss * w_frac).backward()
            ce_sum += float(ce.detach().item()) * w_frac
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if not math.isfinite(ce_sum):
            raise RuntimeError(f"Non-finite loss in {job['job_id']} at step {step+1}")

    val_cooled = evaluate_val(model, val_toks, bpt_scale, ctx, dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.time() - t0
    D_seen = steps * bs * ctx
    U_unique = n_unique_win * ctx
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else str(dev)
    res = dict(
        job=job,
        counts=counts,
        device=gpu_name,
        D_seen_tokens=int(D_seen),
        U_unique_tokens=int(U_unique),
        D_seen_over_N0=float(D_seen / counts["N_nonemb"]),
        U_unique_over_N0=float(U_unique / counts["N_nonemb"]),
        steps=steps,
        bs=bs,
        ctx=ctx,
        bpt_scale=bpt_scale,
        val_y_const_pre_cool=float(val_const_pre_cool),
        val_y_ref_nats=float(val_cooled),
        wall_s=float(wall_s),
    )
    res_p.write_text(json.dumps(res, indent=2))
    print(f"DONE {job['job_id']} val={val_cooled:.4f} (pre={val_const_pre_cool:.4f}) wall={wall_s:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--dump-jobs-only", action="store_true")
    args = ap.parse_args()

    jobs = build_jobs()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    (args.work_dir / "jobs.json").write_text(json.dumps(jobs, indent=2))
    if args.dump_jobs_only:
        print(f"Dumped {len(jobs)} Exp 34 jobs to {args.work_dir / 'jobs.json'}")
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bpt = json.loads((args.data_root / "data" / "bpt.json").read_text())
    bpt_ref = bpt["neox"]["train_first"]["bytes_per_token"]
    bpt_8k = bpt["bpe8k"]["val"]["bytes_per_token"]
    bpt_scale = bpt_ref / bpt_8k

    tok_dir = args.data_root / "data" / "tok" / "bpe8k"
    train_shards = sorted(tok_dir.glob("train-*.u16"))
    assert len(train_shards) >= 1, f"No train shards in {tok_dir}"
    pool = ShardedTokenPool(train_shards)
    val_toks = np.memmap(tok_dir / "val-00000.u16", dtype=np.uint16, mode="r")
    print(f"Exp 34 worker dev={dev} shards={len(train_shards)} total_tok={pool.total:,} bpt_scale={bpt_scale:.5f}", flush=True)

    claims_dir = args.work_dir / "claims"
    runs_dir = args.work_dir / "runs"
    claims_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    for job in jobs:
        jid = job["job_id"]
        out_dir = runs_dir / jid
        if (out_dir / "result.json").exists():
            continue
        claim_p = claims_dir / jid
        try:
            claim_p.mkdir()
        except FileExistsError:
            continue
        try:
            run_job(job, pool, val_toks, bpt_scale, out_dir, dev)
            (claim_p / "done").write_text(f"ok\n")
        except Exception as e:
            (claim_p / "failed").write_text(f"{e}\n")
            raise
    print("EXP 34 WORKER LOOP COMPLETE", flush=True)


if __name__ == "__main__":
    main()
