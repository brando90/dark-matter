"""Experiment 33 standalone MPS/CUDA runner:
Runs all 16 pseudorandomized jobs (8 Part 33A 2x2 tokens-vs-steps dense Transformer +
8 Part 33B 4-width tied/untied NonAttentionSSMLM) on a single GPU using byte-matched DM-4 bpe8k shards.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ssm_model import NonAttentionSSMLM, RMSNorm, SwiGLU, ffn_hidden

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA = ROOT / "data_local_dm4" / "data"
RAW = HERE / "raw"
RAW.mkdir(parents=True, exist_ok=True)

CTX = 512
V_BPE8K = 8192


# ---------------- Dense SwiGLU Transformer (exact DM-4 architecture, MPS/CUDA clean) ----------------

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
        x = x + self.ffn(self.n2(x))
        return x


class DenseTransformerLM(nn.Module):
    def __init__(self, w: int, d: int, V: int, tied: bool = True):
        super().__init__()
        self.w, self.d, self.V, self.tied = w, d, V, tied
        self.emb = nn.Embedding(V, w)
        self.blocks = nn.ModuleList([DenseBlock(w) for _ in range(d)])
        self.norm = RMSNorm(w)
        self.head = nn.Linear(w, V, bias=False)
        if tied:
            self.head.weight = self.emb.weight
        self.apply(self._init_weights)
        if tied:
            self.head.weight = self.emb.weight

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))

    def counts(self) -> dict[str, int]:
        n_emb = self.V * self.w * (1 if self.tied else 2)
        n_nonemb = self.d * (4 * self.w * self.w + 3 * self.w * ffn_hidden(self.w))
        return dict(N_nonemb=int(n_nonemb), N_emb=int(n_emb))


# ---------------- Data & Evaluation ----------------

def load_tokens(path: Path) -> np.ndarray:
    return np.memmap(path, dtype=np.uint16, mode="r")


@torch.no_grad()
def evaluate_val(model: nn.Module, val_toks: np.ndarray, bpt_scale: float, dev: torch.device, n_batches: int = 40, bs: int = 16) -> float:
    model.eval()
    losses = []
    stride = bs * (CTX + 1)
    for b in range(n_batches):
        s = b * stride
        chunk = np.asarray(val_toks[s : s + stride], dtype=np.int64).reshape(bs, CTX + 1)
        x = torch.from_numpy(chunk[:, :-1]).to(dev)
        y = torch.from_numpy(chunk[:, 1:]).to(dev)
        with torch.amp.autocast(dev.type, dtype=torch.bfloat16):
            logits = model(x)
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        losses.append(float(ce.item()))
    model.train()
    return float(np.mean(losses) * bpt_scale)


def run_job(job: dict, train_toks: np.ndarray, val_toks: np.ndarray, bpt_scale: float, dev: torch.device) -> None:
    out_dir = RAW / job["job_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    res_p = out_dir / "result.json"
    if res_p.exists():
        print(f"SKIP {job['job_id']} (exists)", flush=True)
        return

    torch.manual_seed(job["seed"])
    np.random.seed(job["seed"])
    tied = job["tie"] == "tied"
    if job["arch"] == "ssm":
        model = NonAttentionSSMLM(job["w"], job["d"], V_BPE8K, tied=tied).to(dev)
    else:
        model = DenseTransformerLM(job["w"], job["d"], V_BPE8K, tied=tied).to(dev)
    counts = model.counts()

    steps = int(job["steps"])
    bs = int(job["bs"])
    micro_bs = min(bs, 12)
    if bs % micro_bs != 0:
        for cand in (8, 6, 4, 2, 1):
            if bs % cand == 0:
                micro_bs = cand
                break
    assert bs % micro_bs == 0, f"bs={bs} micro_bs={micro_bs}"
    n_micro = bs // micro_bs
    warmup = max(1, int(round(0.05 * steps)))
    lr = float(job["lr"])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.01)
    rng = np.random.default_rng(10000 + job["seed"] * 97 + job["w"])
    max_start = len(train_toks) - (CTX + 1) - 1

    t0 = time.time()
    for step in range(steps):
        lr_cur = lr * (step + 1) / warmup if step < warmup else lr
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        opt.zero_grad(set_to_none=True)
        ce_sum = 0.0
        for _ in range(n_micro):
            starts = rng.integers(0, max_start, size=micro_bs)
            batch = np.stack([train_toks[s : s + CTX + 1] for s in starts]).astype(np.int64)
            x = torch.from_numpy(batch[:, :-1]).to(dev)
            y = torch.from_numpy(batch[:, 1:]).to(dev)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, V_BPE8K), y.reshape(-1))
            (loss / n_micro).backward()
            ce_sum += float(loss.detach().item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 0 or (step + 1) % 500 == 0 or (step + 1) == steps:
            if dev.type == "mps":
                torch.mps.synchronize()
            elif dev.type == "cuda":
                torch.cuda.synchronize()
            print(f"[{job['job_id']}] step {step+1}/{steps} lr={lr_cur:.4g} ce={ce_sum/n_micro:.4f} elapsed={time.time()-t0:.1f}s", flush=True)
        if not math.isfinite(ce_sum):
            raise RuntimeError(f"Non-finite loss in {job['job_id']} at step {step+1}")

    val_y = evaluate_val(model, val_toks, bpt_scale, dev)
    wall_s = time.time() - t0
    D_tok = steps * bs * CTX
    res = dict(
        job=job,
        counts=counts,
        device=str(dev),
        D_tokens=int(D_tok),
        D_ref_tokens=float(D_tok / bpt_scale),
        steps=steps,
        bs=bs,
        ctx=CTX,
        bpt_scale=bpt_scale,
        val_y_ref_nats=val_y,
        wall_s=wall_s,
    )
    res_p.write_text(json.dumps(res, indent=2))
    print(f"DONE {job['job_id']} val_y={val_y:.4f} wall={wall_s:.1f}s", flush=True)


def build_jobs() -> list[dict]:
    jobs = []
    # Part 33A: 2x2 causal tokens D x steps S (w=128, d=4, bpe8k, untied, 2 seeds = 8 runs)
    # N_nonemb = 1,048,576; D_low = 12*N_nonemb = 12,582,912 tok; D_high = 36*N_nonemb = 37,748,736 tok
    cells_33a = [
        ("d12_s1024", 1024, 24, 0.0115),
        ("d36_s1024", 1024, 72, 0.0115 * math.sqrt(3.0)),
        ("d12_s3072", 3072, 8, 0.0115 / math.sqrt(3.0)),
        ("d36_s3072", 3072, 24, 0.0115),
    ]
    for cname, st, bs, lr in cells_33a:
        for seed in (0, 1):
            jobs.append(dict(
                job_id=f"p33a_{cname}_s{seed}",
                part="33A",
                cell=cname,
                arch="dense",
                w=128,
                d=4,
                tie="untied",
                steps=st,
                bs=bs,
                lr=round(lr, 6),
                seed=seed,
            ))

    # Part 33B: Genuinely non-Attention SSM (4 widths x {tied, untied} = 8 runs, matched D = 15 * N_nonemb, >=1000 steps)
    widths_33b = [
        (96, 3, 12, 0.0120),
        (128, 4, 24, 0.0115),
        (160, 5, 32, 0.0105),
        (192, 5, 40, 0.0098),
    ]
    for w, d, bs, lr in widths_33b:
        m_tmp = NonAttentionSSMLM(w, d, V_BPE8K, tied=True)
        n0 = m_tmp.counts()["N_nonemb"]
        D_target = 15.0 * n0
        st = max(1000, int(round(D_target / (bs * CTX))))
        for tie in ("tied", "untied"):
            jobs.append(dict(
                job_id=f"p33b_ssm_w{w}_{tie}",
                part="33B",
                arch="ssm",
                w=w,
                d=d,
                tie=tie,
                steps=st,
                bs=bs,
                lr=lr,
                seed=0,
            ))

    rng = random.Random(20261227)
    rng.shuffle(jobs)
    return jobs


def main() -> None:
    dev = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    bpt = json.loads((DATA / "bpt.json").read_text())
    bpt_ref = bpt["neox"]["train_first"]["bytes_per_token"]
    bpt_8k = bpt["bpe8k"]["val"]["bytes_per_token"]
    bpt_scale = bpt_ref / bpt_8k
    print(f"Device={dev} bpt_ref={bpt_ref:.5f} bpt_8k={bpt_8k:.5f} scale={bpt_scale:.5f}", flush=True)

    train_toks = load_tokens(DATA / "tok" / "bpe8k" / "train-00004.u16")
    val_toks = load_tokens(DATA / "tok" / "bpe8k" / "val-00000.u16")
    print(f"Loaded train={len(train_toks):,} val={len(val_toks):,} bpe8k tokens", flush=True)

    jobs = build_jobs()
    (HERE / "jobs.json").write_text(json.dumps(jobs, indent=2))
    print(f"Starting {len(jobs)} pseudorandomized Exp 33 jobs...", flush=True)
    for job in jobs:
        run_job(job, train_toks, val_toks, bpt_scale, dev)
    print("ALL 16 EXP 33 JOBS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
