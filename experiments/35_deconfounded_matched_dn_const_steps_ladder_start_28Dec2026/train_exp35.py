"""Experiment 35 GPU Trainer:
Deconfounded Matched-D/N_nonemb + Controlled-Steps Ladder:
- 8 smooth constant-aspect-ratio widths w in {64, 96, 128, 160, 192, 224, 256, 288} (d = w // 32, span 95.1x)
- 5 independent seeds per width = 40 runs
- Exact IDENTICAL gradient steps S = {1104, 2208, 3312} at matched D/N_nonemb = {12, 24, 36} across ALL 8 widths
- Lightweight WSD linear cooldown branches (15% of horizon) at r=12, r=24, and r=36 from a single constant-LR trunk.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
EXP34 = HERE.parent / "34_data_repetition_and_conv_continuous_c_start_28Dec2026"
if str(EXP34) not in sys.path:
    sys.path.insert(0, str(EXP34))

from train_exp34 import (  # noqa: E402
    V_BPE8K,
    LanguageModel,
    ShardedTokenPool,
    choose_micro_bs,
    evaluate_val,
    ffn_hidden_smooth,
)

CTX = 256
S_R12 = 1104
S_R24 = 2208
S_R36 = 3312
COOL_FRAC = 0.15


def build_jobs() -> list[dict]:
    jobs = []
    # Smooth LR schedule lr(w) = 0.006 * (128/w)^0.5 (Porian/muP trend, stable with z-loss 1e-4)
    widths = [64, 96, 128, 160, 192, 224, 256, 288]
    for w in widths:
        d = w // 32
        m = LanguageModel("dense", w, d, V_BPE8K, tied=False)
        n0 = m.counts()["N_nonemb"]
        bs = max(2, int(round((24.0 * n0) / (S_R24 * CTX))))
        lr = round(0.0060 * math.sqrt(128.0 / float(w)), 6)
        for seed in range(5):
            jobs.append(dict(
                job_id=f"p35_w{w}_s{seed}",
                arch="dense",
                w=w,
                d=d,
                h=ffn_hidden_smooth(w),
                tie="untied",
                ctx=CTX,
                bs=bs,
                lr=lr,
                steps_r12=S_R12,
                steps_r24=S_R24,
                steps_r36=S_R36,
                seed=seed,
            ))
    # Run fastest widths interleaved with largest widths so multi-GPU workers finish balanced
    rng = random.Random(20261235)
    rng.shuffle(jobs)
    # Sort largest jobs first so 3 workers don't get stuck on one straggler w=288 at the end!
    jobs.sort(key=lambda j: (-j["w"], j["seed"]))
    return jobs


def run_cooldown_branch(
    model_state: dict,
    opt_state: dict,
    arch: str,
    w: int,
    d: int,
    lr: float,
    wd: float,
    start_step: int,
    end_step: int,
    bs: int,
    micro_bs: int,
    win_schedule: np.ndarray,
    pool: ShardedTokenPool,
    val_toks: np.ndarray,
    bpt_scale: float,
    dev: torch.device,
) -> float:
    branch = LanguageModel(arch, w, d, V_BPE8K, tied=False).to(dev)
    branch.load_state_dict(model_state)
    bopt = torch.optim.AdamW(branch.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=wd)
    bopt.load_state_dict(opt_state)
    max_micro = micro_bs
    n_cool = max(1, end_step - start_step)
    for step in range(start_step, end_step):
        frac = (end_step - step) / float(n_cool)
        lr_cur = lr * max(0.0, frac)
        for pg in bopt.param_groups:
            pg["lr"] = lr_cur
        bopt.zero_grad(set_to_none=True)
        wids = win_schedule[step * bs : (step + 1) * bs]
        for s_i in range(0, bs, max_micro):
            sub_wids = wids[s_i : s_i + max_micro]
            w_frac = float(len(sub_wids)) / float(bs)
            batch = pool.get_batch_from_window_ids(sub_wids, CTX)
            x = torch.from_numpy(batch[:, :-1]).to(dev, non_blocking=True)
            y = torch.from_numpy(batch[:, 1:]).to(dev, non_blocking=True)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16):
                logits = branch(x)
                flat_logits = logits.reshape(-1, V_BPE8K)
                ce = F.cross_entropy(flat_logits, y.reshape(-1))
                lse = torch.logsumexp(flat_logits.float(), dim=-1)
                loss = ce + 1e-4 * (lse * lse).mean()
            (loss * w_frac).backward()
        torch.nn.utils.clip_grad_norm_(branch.parameters(), 1.0)
        bopt.step()
    val_y = evaluate_val(branch, val_toks, bpt_scale, CTX, dev)
    del branch, bopt
    return float(val_y)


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

    torch.manual_seed(job["seed"] + 5000)
    np.random.seed(job["seed"] + 5000)
    w, d, bs, lr = int(job["w"]), int(job["d"]), int(job["bs"]), float(job["lr"])
    model = LanguageModel("dense", w, d, V_BPE8K, tied=False).to(dev)
    counts = model.counts()

    total_windows = S_R36 * bs
    max_windows = (pool.total - (CTX + 1)) // CTX
    assert total_windows <= max_windows, f"Need {total_windows} windows, pool has {max_windows}"
    pool_rng = np.random.default_rng(35000000 + job["seed"] * 1009 + w)
    win_schedule = pool_rng.choice(max_windows, size=total_windows, replace=False)

    max_micro = 32 if w <= 160 else (24 if w <= 224 else 16)
    micro_bs = max_micro
    warmup = 100
    wd = 1e-4 / lr
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-8, weight_decay=wd)

    c12_start = S_R12 - int(round(COOL_FRAC * S_R12))
    c24_start = S_R24 - int(round(COOL_FRAC * S_R24))
    c36_start = S_R36 - int(round(COOL_FRAC * S_R36))

    evals = {}
    t0 = time.time()
    for step in range(S_R36):
        if step == c12_start:
            ms = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            os_ = copy.deepcopy(opt.state_dict())
            evals["r12_cool"] = run_cooldown_branch(
                ms, os_, "dense", w, d, lr, wd, c12_start, S_R12, bs, micro_bs, win_schedule, pool, val_toks, bpt_scale, dev
            )
            del ms, os_
        elif step == c24_start:
            ms = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            os_ = copy.deepcopy(opt.state_dict())
            evals["r24_cool"] = run_cooldown_branch(
                ms, os_, "dense", w, d, lr, wd, c24_start, S_R24, bs, micro_bs, win_schedule, pool, val_toks, bpt_scale, dev
            )
            del ms, os_

        if step < warmup:
            lr_cur = lr * (step + 1) / warmup
        elif step >= c36_start:
            frac = (S_R36 - step) / float(S_R36 - c36_start)
            lr_cur = lr * max(0.0, frac)
        else:
            lr_cur = lr
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        opt.zero_grad(set_to_none=True)
        wids = win_schedule[step * bs : (step + 1) * bs]
        ce_sum = 0.0
        for s_i in range(0, bs, max_micro):
            sub_wids = wids[s_i : s_i + max_micro]
            w_frac = float(len(sub_wids)) / float(bs)
            batch = pool.get_batch_from_window_ids(sub_wids, CTX)
            x = torch.from_numpy(batch[:, :-1]).to(dev, non_blocking=True)
            y = torch.from_numpy(batch[:, 1:]).to(dev, non_blocking=True)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16):
                logits = model(x)
                flat_logits = logits.reshape(-1, V_BPE8K)
                ce = F.cross_entropy(flat_logits, y.reshape(-1))
                lse = torch.logsumexp(flat_logits.float(), dim=-1)
                loss = ce + 1e-4 * (lse * lse).mean()
            (loss * w_frac).backward()
            ce_sum += float(ce.detach().item()) * w_frac
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if not math.isfinite(ce_sum):
            raise RuntimeError(f"Non-finite loss in {job['job_id']} at step {step+1}")

        if step + 1 == S_R12:
            evals["r12_const"] = evaluate_val(model, val_toks, bpt_scale, CTX, dev)
        elif step + 1 == S_R24:
            evals["r24_const"] = evaluate_val(model, val_toks, bpt_scale, CTX, dev)

    evals["r36_cool"] = evaluate_val(model, val_toks, bpt_scale, CTX, dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.time() - t0
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else str(dev)
    res = dict(
        job=job,
        counts=counts,
        device=gpu_name,
        D_r12=int(S_R12 * bs * CTX),
        D_r24=int(S_R24 * bs * CTX),
        D_r36=int(S_R36 * bs * CTX),
        ratio_r12=float((S_R12 * bs * CTX) / counts["N_nonemb"]),
        ratio_r24=float((S_R24 * bs * CTX) / counts["N_nonemb"]),
        ratio_r36=float((S_R36 * bs * CTX) / counts["N_nonemb"]),
        bpt_scale=bpt_scale,
        evals=evals,
        wall_s=float(wall_s),
    )
    res_p.write_text(json.dumps(res, indent=2))
    print(
        f"DONE {job['job_id']} r12={evals['r12_cool']:.4f} r24={evals['r24_cool']:.4f} r36={evals['r36_cool']:.4f} wall={wall_s:.1f}s",
        flush=True,
    )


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
        print(f"Dumped {len(jobs)} Exp 35 jobs to {args.work_dir / 'jobs.json'}")
        return

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bpt = json.loads((args.data_root / "data" / "bpt.json").read_text())
    bpt_ref = bpt["neox"]["train_first"]["bytes_per_token"]
    bpt_8k = bpt["bpe8k"]["val"]["bytes_per_token"]
    bpt_scale = bpt_ref / bpt_8k

    tok_dir = args.data_root / "data" / "tok" / "bpe8k"
    train_shards = sorted(tok_dir.glob("train-*.u16"))
    pool = ShardedTokenPool(train_shards)
    val_toks = np.memmap(tok_dir / "val-00000.u16", dtype=np.uint16, mode="r")
    print(f"Exp 35 worker dev={dev} shards={len(train_shards)} total_tok={pool.total:,} bpt_scale={bpt_scale:.5f}", flush=True)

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
            (claim_p / "done").write_text("ok\n")
        except Exception as e:
            (claim_p / "failed").write_text(f"{e}\n")
            raise
    print("EXP 35 WORKER LOOP COMPLETE", flush=True)


if __name__ == "__main__":
    main()
