"""Fixed design and reproducible window indices. No model imports."""
import hashlib
import numpy as np

DEPTHS = (4, 5, 6, 7, 9, 11, 14, 15, 16, 17)
SEEDS = range(4)
CTX = 128
STEPS = 160
TRAIN = 126_698_974
FILES = {
    "tok/bpe8k/train-00004.u16": "16199f17e00b1512a4880f4bb25dc09d66cf930dd2d16a7f991a7d2917cf9aa7",
    "tok/bpe8k/val-00000.u16": "1c778d409e1c3ef212a9152e3d860f833e749e60df8b6676b2b2585c977a8084",
    "bpt.json": "84ca9965405e36e4d00a58da20b0250dd5b467f8627fe00ecb585b580891afd0",
}
TRAINER = "7c74aad9a37219435ba3be27b8ac982baad73db511633bf9fe572f885774a99d"


def spec(d, s):
    w = 64 * d
    b = round(d**3 / 64)
    return dict(depth=d, width=w, seed=s, k=410000 + 100*d + s, batch=b,
                body=13*d*w*w, embeddings=16384*w, tokens=3*STEPS*b*CTX,
                peak_lr=0.0006*(768/w)**0.5)


def windows(cfg):
    n = STEPS * cfg["batch"]
    k = cfg["k"]
    ids = np.random.default_rng(k + 1000000).permutation((TRAIN-1)//CTX)[:3*n]
    rng = np.random.default_rng(k + 2000000)
    repeat = np.concatenate([rng.permutation(ids[:n]) for _ in range(2)])
    if len(np.unique(ids)) != 3*n or np.intersect1d(ids[n:], repeat).size:
        raise ValueError("truncated or overlapping windows")
    return {"trunk": ids[:n], "fresh": ids[n:], "repeat": repeat}


def fingerprints(blocks):
    return {name: hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
            for name, ids in blocks.items()}


def rate(peak, j):
    return peak * min(1., j/40, (481-j)/80)
