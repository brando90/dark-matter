"""Run the frozen Experiment 41 design. Save one atomic receipt per start."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from design41 import CTX, DEPTHS, FILES, SEEDS, STEPS, TRAIN, TRAINER, fingerprints, rate, spec, windows

HERE = Path(__file__).resolve().parent
parent = next(HERE.parent.glob("36_prospective_1p9b*"), HERE)
sys.path.insert(0, str(parent))
import train_exp36_gpu as base

DEV = torch.device("cuda")


def write(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def model(d):
    return base.FlexLanguageModel("dense", 64*d, d, d, 192*d, tied=False).to(DEV)


def sanity(pool, val):
    torch.manual_seed(419999)
    m = model(4)
    block = np.array([0])
    x, y = pool.get_batch_xy(block, CTX)
    assert torch.equal(x[:, 1:], y[:, :-1]) and y[0, -1] == pool.toks[CTX]
    assert not torch.equal(x[0], val[:CTX])
    with torch.no_grad():
        zero = F.cross_entropy(torch.zeros(CTX, 8192, device=DEV), y[0]).item()
        logits = m(x).float()[0]
        initial = F.cross_entropy(logits, y[0]).item()
        manual = (torch.logsumexp(logits, dim=-1) - logits[torch.arange(CTX), y[0]]).mean().item()
        blank = F.cross_entropy(m(torch.zeros_like(x))[0], y[0]).item()
    assert abs(zero-math.log(8192)) < 1e-5 and abs(initial-manual) < 1e-5
    assert abs(initial-zero) < 2
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.)
    for _ in range(32):
        base.step_once(m, opt, 0.001, block, CTX, 1, pool, DEV, True)
    with torch.no_grad():
        end = F.cross_entropy(m(x)[0], y[0]).item()
    assert end < initial
    return dict(uniform=zero, initial=initial, manual=manual, blank=blank, after32=end,
                shifted=True, split_hashes=FILES, trainer=TRAINER)


def family(d, s, pool, val, scale):
    cfg = spec(d, s)
    idx = windows(cfg)
    start = time.monotonic()
    b, lr = cfg["batch"], cfg["peak_lr"]
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(cfg["k"])
    m = model(d)
    assert m.counts() == dict(N_nonemb=cfg["body"], N_emb=cfg["embeddings"])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(.9, .99), eps=1e-8,
                            weight_decay=1e-4/lr, fused=True)

    def train(name, offset):
        indices = torch.as_tensor(idx[name], device=DEV).view(-1, b)
        for j, batch in enumerate(indices, start=offset+1):
            base.step_once(m, opt, rate(lr, j), batch, CTX, b, pool, DEV, j % 40 == 0)

    train("trunk", 0)
    arms = ["fresh"]
    if d >= 14:
        arms.append("repeat")
        snapshot = copy.deepcopy((m.state_dict(), opt.state_dict()))
    scores = {}
    for name in arms:
        if name == "repeat":
            m.load_state_dict(snapshot[0])
            opt.load_state_dict(snapshot[1])
            assert all(torch.equal(v, snapshot[0][k]) for k, v in m.state_dict().items())
            assert all(state["step"].item() == STEPS for state in opt.state.values())
        train(name, STEPS)
        scores[name] = base.evaluate_val(m, val, scale, CTX, DEV, n_batches=32, bs=16)
    torch.cuda.synchronize()
    return dict(config=cfg, windows=fingerprints(idx), scores=scores, seconds=time.monotonic()-start,
                device=torch.cuda.get_device_name(), peak_bytes=torch.cuda.max_memory_allocated(),
                scale=scale, torch=torch.__version__, numpy=np.__version__, python=platform.python_version())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path, help="DM4 data directory containing bpt.json")
    p.add_argument("out", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == torch.cuda.device_count() == 1
    assert 0 <= args.shard < args.shards
    assert torch.cuda.is_bf16_supported()
    assert hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest() == TRAINER
    for file, expected in FILES.items():
        if hashlib.sha256((args.data/file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Wrong data: {file}")
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    root = args.data/"tok/bpe8k"
    pool = base.FastTokenPool([root/"train-00004.u16"], DEV)
    assert pool.total == TRAIN
    val = torch.as_tensor(np.fromfile(root/"val-00000.u16", dtype=np.uint16).astype(np.int32), device=DEV)
    assert len(val) >= 32*16*129
    for toks in (pool.toks, val):
        assert toks.min() >= 0 and toks.max() < 8192
    bpt = json.loads((args.data/"bpt.json").read_text())
    scale = bpt["neox"]["train_first"]["bytes_per_token"]/bpt["bpe8k"]["val"]["bytes_per_token"]
    checks = sanity(pool, val)
    write(out/f"sanity_{args.shard}.json", checks)
    print("sanity OK", checks["initial"], checks["after32"], flush=True)
    # Visit all sizes before adding further seeds. Never select based on scores.
    jobs = [(d, s) for s in SEEDS for d in reversed(DEPTHS)]
    for d, s in jobs[args.shard::args.shards]:
        path = out/f"d{d:02d}_s{s}.json"
        if path.exists():
            continue
        print("begin", path.stem, flush=True)
        record = family(d, s, pool, val, scale)
        write(path, record)
        print("saved", path.stem, round(record["seconds"], 2), record["peak_bytes"], flush=True)


if __name__ == "__main__":
    main()
