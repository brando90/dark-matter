"""Experiment 36 Uniform-GPU Trainer (Pillar 36C-1 & Pillar 36C-2):
- Pillar 36C-1: Shared-checkpoint, fixed-100-step warmup, matched-120-step WSD linear cooldown
  data-repetition causal attribution (3 widths w in {64, 96, 128} x 4 seeds = 12 shared trunks
  producing 36 evaluated arm endpoints: A_short_shared, B_rep_shared, C_fresh_shared).
- Pillar 36C-2: Strictly matched 7-width exact-cubic (d in {2..8}, w=16*d in {32..128}, nh=d, h=48*d)
  DenseTransformer vs. NonAttentionCausalConvLM x {tied, untied} x 3 paired seeds = 84 GPU runs
  at matched D/N0 ~= 12, constant S=800 steps, ctx=128, and identical per-(d, seed) token streams.

Preregistration frozen on origin/main at commit 18b935f prior to execution.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

V_BPE8K = 8192


def ffn_hidden_smooth_32(w: int) -> int:
    return 32 * max(1, int(round((8.0 * w / 3.0) / 32.0)))


class RMSNorm(nn.Module):
    def __init__(self, w: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(w))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLUFlex(nn.Module):
    def __init__(self, w: int, h: int):
        super().__init__()
        self.w1 = nn.Linear(w, h, bias=False)
        self.w2 = nn.Linear(w, h, bias=False)
        self.w3 = nn.Linear(h, w, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class CausalSelfAttnFlex(nn.Module):
    def __init__(self, w: int, nh: int):
        super().__init__()
        assert w % nh == 0, f"w={w} not divisible by nh={nh}"
        self.nh = nh
        self.hd = w // nh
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


class FlexBlock(nn.Module):
    def __init__(self, arch: str, w: int, nh: int, h: int):
        super().__init__()
        self.n1 = RMSNorm(w)
        self.mixer = CausalSelfAttnFlex(w, nh) if arch == "dense" else GatedMultiScaleCausalConvMixer(w)
        self.n2 = RMSNorm(w)
        self.ffn = SwiGLUFlex(w, h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.n1(x))
        return x + self.ffn(self.n2(x))


class FlexLanguageModel(nn.Module):
    def __init__(self, arch: str, w: int, d: int, nh: int, h: int, V: int = V_BPE8K, tied: bool = True):
        super().__init__()
        self.arch, self.w, self.d, self.nh, self.h, self.V, self.tied = arch, w, d, nh, h, V, tied
        self.emb = nn.Embedding(V, w)
        self.blocks = nn.ModuleList([FlexBlock(arch, w, nh, h) for _ in range(d)])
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


class FastTokenPool:
    """Zero-copy unified-memory / device token pool for fast deterministic window slicing."""

    def __init__(self, shard_paths: list[Path], dev: torch.device):
        arrays = [np.asarray(np.memmap(p, dtype=np.uint16, mode="r"), dtype=np.int32) for p in shard_paths]
        full = np.concatenate(arrays) if len(arrays) > 1 else arrays[0]
        self.total = int(len(full))
        # Keep int32 on device (~506 MB for 126.7M tokens on 64 GiB unified memory)
        self.toks = torch.from_numpy(full).to(dev)
        self.dev = dev
        self._offsets_cache: dict[int, torch.Tensor] = {}

    def get_batch_xy(self, win_ids: np.ndarray | torch.Tensor, ctx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if ctx not in self._offsets_cache:
            self._offsets_cache[ctx] = torch.arange(ctx + 1, device=self.dev, dtype=torch.int64)
        offs = self._offsets_cache[ctx]
        starts = (win_ids if isinstance(win_ids, torch.Tensor) else torch.as_tensor(win_ids, device=self.dev, dtype=torch.int64)) * ctx
        chunk = self.toks[starts[:, None] + offs[None, :]].long()
        return chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def evaluate_val(
    model: nn.Module,
    val_toks_dev: torch.Tensor,
    bpt_scale: float,
    ctx: int,
    dev: torch.device,
    n_batches: int = 80,
    bs: int = 16,
) -> float:
    model.eval()
    losses = []
    stride = bs * (ctx + 1)
    max_b = min(n_batches, int(val_toks_dev.numel()) // stride)
    ac_type = "cuda" if dev.type == "cuda" else ("mps" if dev.type == "mps" else "cpu")
    for b in range(max_b):
        s = b * stride
        chunk = val_toks_dev[s : s + stride].view(bs, ctx + 1).long()
        x, y = chunk[:, :-1], chunk[:, 1:]
        with torch.amp.autocast(ac_type, dtype=torch.bfloat16):
            logits = model(x)
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        losses.append(float(ce.item()))
    model.train()
    out_val = float(np.mean(losses) * bpt_scale)
    if not math.isfinite(out_val):
        raise RuntimeError(f"Non-finite validation loss: {out_val}")
    return out_val


def step_once(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    lr_cur: float,
    wids: np.ndarray,
    ctx: int,
    max_micro: int,
    pool: FastTokenPool,
    dev: torch.device,
    check_finite: bool = False,
) -> None:
    for pg in opt.param_groups:
        pg["lr"] = lr_cur
    opt.zero_grad(set_to_none=True)
    bs = len(wids)
    ac_type = "cuda" if dev.type == "cuda" else ("mps" if dev.type == "mps" else "cpu")
    last_ce = None
    for s_i in range(0, bs, max_micro):
        sub_wids = wids[s_i : s_i + max_micro]
        w_frac = float(len(sub_wids)) / float(bs)
        x, y = pool.get_batch_xy(sub_wids, ctx)
        with torch.amp.autocast(ac_type, dtype=torch.bfloat16):
            logits = model(x)
            flat_logits = logits.reshape(-1, V_BPE8K)
        fl_f = flat_logits.float()
        lse = torch.logsumexp(fl_f, dim=-1)
        ce = (lse - fl_f.gather(1, y.reshape(-1, 1)).squeeze(1)).mean()
        loss = ce + 1e-4 * (lse * lse).mean()
        (loss * w_frac).backward()
        last_ce = ce.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if check_finite and last_ce is not None:
        v = float(last_ce.item())
        if not math.isfinite(v):
            raise RuntimeError(f"Non-finite training loss: {v}")


def sync_dev(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def clone_state(model: nn.Module, opt: torch.optim.Optimizer) -> tuple[dict[str, Any], dict[str, Any]]:
    ms = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    os_ = copy.deepcopy(opt.state_dict())
    return ms, os_


def restore_branch(
    arch: str,
    w: int,
    d: int,
    nh: int,
    h: int,
    tied: bool,
    lr: float,
    wd: float,
    ms: dict[str, Any],
    os_: dict[str, Any],
    dev: torch.device,
) -> tuple[FlexLanguageModel, torch.optim.AdamW]:
    m = FlexLanguageModel(arch, w, d, nh, h, V=V_BPE8K, tied=tied).to(dev)
    m.load_state_dict(ms)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=wd)
    opt.load_state_dict(copy.deepcopy(os_))
    for state in opt.state.values():
        for k, v in list(state.items()):
            if isinstance(v, torch.Tensor) and k != "step":
                state[k] = v.to(dev)
    return m, opt


def run_part_c1_trunk_family(
    spec: dict[str, Any],
    pool: FastTokenPool,
    val_toks_dev: torch.Tensor,
    bpt_scale: float,
    out_root: Path,
    dev: torch.device,
    dev_label: str,
    compile_model: bool = False,
) -> None:
    fid = spec["family_id"]
    res_p = out_root / fid / "result.json"
    if res_p.exists():
        return
    (out_root / fid).mkdir(parents=True, exist_ok=True)

    w, d, nh, h = int(spec["w"]), int(spec["d"]), int(spec["nh"]), int(spec["h"])
    bs, lr = int(spec["bs"]), float(spec["lr"])
    s0 = int(spec["s0"])
    s3 = 3 * s0
    warmup = 100
    cool_steps = 120
    ctx = 256
    seed = int(spec["seed"])
    assert s0 > warmup + cool_steps

    torch.manual_seed(36100 + seed * 97 + w)
    np.random.seed(36100 + seed * 97 + w)
    model = FlexLanguageModel("dense", w, d, nh, h, V=V_BPE8K, tied=False).to(dev)
    counts = model.counts()
    if compile_model:
        model.compile()

    n_win_12 = s0 * bs
    n_win_36 = s3 * bs
    max_windows = (pool.total - (ctx + 1)) // ctx
    assert n_win_36 <= max_windows, f"Need {n_win_36} windows, pool has {max_windows}"
    rng = np.random.default_rng(36100000 + seed * 1009 + w)
    perm_36 = rng.permutation(max_windows)[:n_win_36]
    win_ep1 = perm_36[:n_win_12]
    win_fresh_2_3 = perm_36[n_win_12:n_win_36]
    ep2_rng = np.random.default_rng(36200000 + seed * 1009 + w * 17 + 2)
    ep3_rng = np.random.default_rng(36200000 + seed * 1009 + w * 17 + 3)
    win_rep_2_3 = np.concatenate([ep2_rng.permutation(win_ep1), ep3_rng.permutation(win_ep1)])
    assert len(win_fresh_2_3) == 2 * n_win_12 and len(win_rep_2_3) == 2 * n_win_12

    wd = 1e-4 / lr
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=wd)
    max_micro = 32
    a_cool_start = s0 - cool_steps

    win_ep1_dev = torch.as_tensor(win_ep1, device=dev, dtype=torch.int64)
    win_rep_dev = torch.as_tensor(win_rep_2_3, device=dev, dtype=torch.int64)
    win_fresh_dev = torch.as_tensor(win_fresh_2_3, device=dev, dtype=torch.int64)

    t0 = time.time()
    ms_pre_a, os_pre_a = None, None
    val_pre_cool_a = None
    for step in range(s0):
        if step == a_cool_start:
            val_pre_cool_a = evaluate_val(model, val_toks_dev, bpt_scale, ctx, dev)
            ms_pre_a, os_pre_a = clone_state(model, opt)
        lr_cur = lr * (step + 1) / warmup if step < warmup else lr
        wids = win_ep1_dev[step * bs : (step + 1) * bs]
        step_once(model, opt, lr_cur, wids, ctx, max_micro, pool, dev)

    val_epoch1_end = evaluate_val(model, val_toks_dev, bpt_scale, ctx, dev)
    ms_s0, os_s0 = clone_state(model, opt)
    del model, opt

    # Branch A_short_shared: 120-step linear cooldown from step s0 - 120 to s0 on win_ep1
    m_a, opt_a = restore_branch("dense", w, d, nh, h, False, lr, wd, ms_pre_a, os_pre_a, dev)
    if compile_model:
        m_a.compile()
    for idx_c, step in enumerate(range(a_cool_start, s0)):
        frac = (cool_steps - idx_c) / float(cool_steps)
        lr_cur = lr * max(0.0, frac)
        wids = win_ep1_dev[step * bs : (step + 1) * bs]
        step_once(m_a, opt_a, lr_cur, wids, ctx, max_micro, pool, dev)
    val_a_cooled = evaluate_val(m_a, val_toks_dev, bpt_scale, ctx, dev)
    del m_a, opt_a, ms_pre_a, os_pre_a

    # Branch B_rep_shared & Branch C_fresh_shared from IDENTICAL step-s0 checkpoint
    arm_results = {
        "A_short_shared": dict(
            steps=s0,
            warmup_steps=warmup,
            cooldown_steps=cool_steps,
            D_seen_tokens=int(s0 * bs * ctx),
            U_unique_tokens=int(n_win_12 * ctx),
            val_pre_cool_ref_nats=float(val_pre_cool_a),
            val_y_ref_nats=float(val_a_cooled),
        )
    }
    ext_len = 2 * s0
    ext_cool_start = ext_len - cool_steps
    for arm_name, ext_wins_dev, u_tok in [
        ("B_rep_shared", win_rep_dev, int(n_win_12 * ctx)),
        ("C_fresh_shared", win_fresh_dev, int(n_win_36 * ctx)),
    ]:
        mb, optb = restore_branch("dense", w, d, nh, h, False, lr, wd, ms_s0, os_s0, dev)
        if compile_model:
            mb.compile()
        val_pre = None
        for e_step in range(ext_len):
            if e_step == ext_cool_start:
                val_pre = evaluate_val(mb, val_toks_dev, bpt_scale, ctx, dev)
            if e_step >= ext_cool_start:
                idx_c = e_step - ext_cool_start
                lr_cur = lr * max(0.0, (cool_steps - idx_c) / float(cool_steps))
            else:
                lr_cur = lr
            wids = ext_wins_dev[e_step * bs : (e_step + 1) * bs]
            step_once(mb, optb, lr_cur, wids, ctx, max_micro, pool, dev)
        val_end = evaluate_val(mb, val_toks_dev, bpt_scale, ctx, dev)
        arm_results[arm_name] = dict(
            steps=s3,
            warmup_steps=warmup,
            cooldown_steps=cool_steps,
            D_seen_tokens=int(s3 * bs * ctx),
            U_unique_tokens=u_tok,
            val_epoch1_shared_trunk_ref_nats=float(val_epoch1_end),
            val_pre_cool_ref_nats=float(val_pre),
            val_y_ref_nats=float(val_end),
        )
        del mb, optb

    del ms_s0, os_s0
    sync_dev(dev)
    wall_s = time.time() - t0
    rec = dict(
        spec=spec,
        counts=counts,
        device=dev_label,
        ctx=ctx,
        bpt_scale=bpt_scale,
        val_epoch1_shared_trunk_ref_nats=float(val_epoch1_end),
        arms=arm_results,
        wall_s=float(wall_s),
    )
    tmp_p = out_root / fid / f"result.json.tmp.{os.getpid()}"
    tmp_p.write_text(json.dumps(rec, indent=2))
    os.replace(tmp_p, res_p)
    d_steps = arm_results["B_rep_shared"]["val_y_ref_nats"] - arm_results["A_short_shared"]["val_y_ref_nats"]
    d_uniq = arm_results["C_fresh_shared"]["val_y_ref_nats"] - arm_results["B_rep_shared"]["val_y_ref_nats"]
    print(
        f"[36C-1 DONE] {fid:14s} A={arm_results['A_short_shared']['val_y_ref_nats']:.4f} "
        f"B={arm_results['B_rep_shared']['val_y_ref_nats']:.4f} C={arm_results['C_fresh_shared']['val_y_ref_nats']:.4f} "
        f"d_steps={d_steps:+.4f} d_uniq={d_uniq:+.4f} wall={wall_s:.1f}s",
        flush=True,
    )


def run_part_c2_job(
    job: dict[str, Any],
    pool: FastTokenPool,
    val_toks_dev: torch.Tensor,
    bpt_scale: float,
    out_root: Path,
    dev: torch.device,
    dev_label: str,
    atomic_claim: bool = False,
) -> None:
    jid = job["job_id"]
    res_p = out_root / jid / "result.json"
    if res_p.exists():
        return
    if atomic_claim:
        out_root.mkdir(parents=True, exist_ok=True)
        try:
            os.mkdir(out_root / jid)
        except FileExistsError:
            return
    else:
        (out_root / jid).mkdir(parents=True, exist_ok=True)

    arch = str(job["arch"])
    w, d, nh, h = int(job["w"]), int(job["d"]), int(job["nh"]), int(job["h"])
    tied = job["tie"] == "tied"
    bs, lr, steps, ctx = int(job["bs"]), float(job["lr"]), int(job["steps"]), int(job["ctx"])
    warmup, cool_steps = int(job["warmup"]), int(job["cool_steps"])
    seed = int(job["seed"])

    # Paired initialization & IDENTICAL per-(d, seed) token window stream across all 4 (arch, tie) arms!
    torch.manual_seed(36200 + seed * 131 + d * 17)
    np.random.seed(36200 + seed * 131 + d * 17)
    model = FlexLanguageModel(arch, w, d, nh, h, V=V_BPE8K, tied=tied).to(dev)
    counts = model.counts()

    total_win = steps * bs
    max_windows = (pool.total - (ctx + 1)) // ctx
    assert total_win <= max_windows, f"Need {total_win} windows, pool has {max_windows}"
    stream_rng = np.random.default_rng(36300000 + seed * 1009 + d * 37)
    win_schedule = stream_rng.permutation(max_windows)[:total_win]

    wd = 1e-4 / lr
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=wd)
    max_micro = 64
    cool_start = steps - cool_steps

    win_schedule_dev = torch.as_tensor(win_schedule, device=dev, dtype=torch.int64)
    t0 = time.time()
    val_pre_cool = None
    for step in range(steps):
        if step == cool_start:
            val_pre_cool = evaluate_val(model, val_toks_dev, bpt_scale, ctx, dev)
        if step < warmup:
            lr_cur = lr * (step + 1) / warmup
        elif step >= cool_start:
            lr_cur = lr * max(0.0, (steps - step) / float(cool_steps))
        else:
            lr_cur = lr
        wids = win_schedule_dev[step * bs : (step + 1) * bs]
        step_once(model, opt, lr_cur, wids, ctx, max_micro, pool, dev)

    val_cooled = evaluate_val(model, val_toks_dev, bpt_scale, ctx, dev)
    sync_dev(dev)
    wall_s = time.time() - t0
    D_tok = steps * bs * ctx
    rec = dict(
        job=job,
        counts=counts,
        device=dev_label,
        D_tokens=int(D_tok),
        D_over_N0=float(D_tok / counts["N_nonemb"]),
        bpt_scale=bpt_scale,
        val_pre_cool_ref_nats=float(val_pre_cool),
        val_y_ref_nats=float(val_cooled),
        wall_s=float(wall_s),
    )
    tmp_p = out_root / jid / f"result.json.tmp.{os.getpid()}"
    tmp_p.write_text(json.dumps(rec, indent=2))
    os.replace(tmp_p, res_p)
    print(f"[36C-2 DONE] {jid:28s} N0={counts['N_nonemb']/1e6:5.3f}M val={val_cooled:.4f} wall={wall_s:.1f}s", flush=True)


def build_c1_specs() -> list[dict[str, Any]]:
    specs = []
    # Exact D/N0 = 12.0000 at S0 (36.0000 at 3*S0) across w in {64, 96, 128}
    cfg = [
        (64, 2, 2, ffn_hidden_smooth_32(64), 6, 736, round(0.006 * math.sqrt(128.0 / 64.0), 6)),
        (96, 3, 3, ffn_hidden_smooth_32(96), 16, 972, round(0.006 * math.sqrt(128.0 / 96.0), 6)),
        (128, 4, 4, ffn_hidden_smooth_32(128), 32, 1176, 0.006000),
    ]
    for seed in range(4):
        for w, d, nh, h, bs, s0, lr in cfg:
            specs.append(dict(
                family_id=f"c1_w{w}_s{seed}",
                w=w, d=d, nh=nh, h=h, bs=bs, s0=s0, lr=lr, seed=seed,
            ))
    return specs


def build_c2_jobs() -> list[dict[str, Any]]:
    jobs = []
    ctx = 128
    steps = 800
    warmup = 80
    cool_steps = 120
    # G = 7 exact-cubic widths d in {2..8}, w = 16*d, nh = d (hd = 16), h = 48*d (exact h/w = 3.0)
    for seed in range(3):
        for d in (2, 3, 4, 5, 6, 7, 8):
            w = 16 * d
            nh = d
            h = 48 * d
            n0_dense = d * (4 * w * w + 3 * w * h)
            bs = max(3, int(round((12.0 * n0_dense) / (steps * ctx))))
            lr = round(0.006 * math.sqrt(128.0 / float(w)), 6)
            for arch in ("dense", "causal_conv"):
                for tie in ("tied", "untied"):
                    jobs.append(dict(
                        job_id=f"c2_{arch}_d{d}_w{w}_{tie}_s{seed}",
                        arch=arch,
                        d=d,
                        w=w,
                        nh=nh,
                        h=h,
                        tie=tie,
                        bs=bs,
                        lr=lr,
                        steps=steps,
                        warmup=warmup,
                        cool_steps=cool_steps,
                        ctx=ctx,
                        seed=seed,
                        split="train" if d <= 6 else "test_unseen_large",
                    ))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data_local_dm4",
    )
    ap.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "raw",
    )
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--cpu-threads", type=int, default=0)
    ap.add_argument("--device-label", type=str, default="")
    ap.add_argument("--claim-unstarted-c2", action="store_true")
    ap.add_argument("--only-c1-family", type=str, default="")
    ap.add_argument("--compile-model", action="store_true")
    args = ap.parse_args()
    assert 0 <= args.shard_idx < args.num_shards

    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        dev_label = args.device_label or torch.cuda.get_device_name(0)
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
        dev_label = args.device_label or "Apple-Silicon-MPS-bfloat16"
    else:
        dev = torch.device("cpu")
        dev_label = args.device_label or "cpu"

    bpt = json.loads((args.data_root / "data" / "bpt.json").read_text())
    bpt_scale = float(bpt["neox"]["train_first"]["bytes_per_token"] / bpt["bpe8k"]["val"]["bytes_per_token"])
    tok_dir = args.data_root / "data" / "tok" / "bpe8k"
    shards = sorted(tok_dir.glob("train-*.u16"))
    assert shards, f"Missing train-*.u16 in {tok_dir}"
    pool = FastTokenPool(shards, dev=dev)
    val_np = np.asarray(np.memmap(tok_dir / "val-00000.u16", dtype=np.uint16, mode="r"), dtype=np.int32)
    val_toks_dev = torch.from_numpy(val_np).to(dev)

    c1_specs_all = build_c1_specs()
    c2_jobs_all = build_c2_jobs()
    if args.only_c1_family:
        c1_specs = [sp for sp in c1_specs_all if sp["family_id"] == args.only_c1_family]
        assert len(c1_specs) == 1, f"Unknown family_id {args.only_c1_family}"
        c2_jobs = []
    elif args.claim_unstarted_c2:
        c1_specs = []
        # Process largest d first (Longest-Processing-Time-First scheduling!) so no heavy d=8 job starts late
        c2_jobs = sorted(c2_jobs_all, key=lambda j: (-int(j["d"]), int(j["seed"]), str(j["arch"]), str(j["tie"])))
    else:
        c1_specs = [sp for idx, sp in enumerate(c1_specs_all) if idx % args.num_shards == args.shard_idx]
        c2_jobs = [jb for idx, jb in enumerate(c2_jobs_all) if idx % args.num_shards == args.shard_idx]
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    if args.shard_idx == 0:
        (args.raw_dir / "manifest.json").write_text(
            json.dumps(
                dict(
                    device=dev_label,
                    n_c1_trunks=len(c1_specs_all),
                    n_c1_endpoints=3 * len(c1_specs_all),
                    n_c2_jobs=len(c2_jobs_all),
                    num_shards=args.num_shards,
                ),
                indent=2,
            )
        )
    print(
        f"Exp 36 trainer shard={args.shard_idx}/{args.num_shards} dev={dev_label} pool_tokens={pool.total:,} "
        f"c1_trunks={len(c1_specs)}/{len(c1_specs_all)} c2_jobs={len(c2_jobs)}/{len(c2_jobs_all)} bpt_scale={bpt_scale:.5f}",
        flush=True,
    )

    t_start = time.time()
    print("=== STARTING PILLAR 36C-1: SHARED-CHECKPOINT FIXED-WARMUP DATA REPETITION (12 TRUNKS / 36 ENDPOINTS) ===", flush=True)
    for sp in c1_specs:
        run_part_c1_trunk_family(
            sp,
            pool,
            val_toks_dev,
            bpt_scale,
            args.raw_dir / "part_c1",
            dev,
            dev_label,
            compile_model=args.compile_model,
        )

    print("=== STARTING PILLAR 36C-2: MATCHED 7-WIDTH EXACT-CUBIC DENSE-VS-CAUSAL-CONV (84 RUNS) ===", flush=True)
    for jb in c2_jobs:
        run_part_c2_job(
            jb,
            pool,
            val_toks_dev,
            bpt_scale,
            args.raw_dir / "part_c2",
            dev,
            dev_label,
            atomic_claim=args.claim_unstarted_c2,
        )

    print(f"=== EXP 36 ALL 120 GPU ENDPOINTS COMPLETE in {(time.time() - t_start)/60.0:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
