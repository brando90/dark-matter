"""Write a synthetic DM-4 ladder with a KNOWN c and a KNOWN second term in train.py's result.json format (2026-11-30).

    python make_fake_runs.py --out fake/pos --c 0.4 --B 3.0 [--phase2]     # positive control (second term present)
    python make_fake_runs.py --out fake/null --c 0.4 --B 0                  # null control (no second term)

One result.json per phase-1 const row of ../dm4_embedding_ladder/runs.csv (and phase 2 with --phase2): N_nonemb and N_emb from the
row, y = E_g + A n^-alpha + B n^-beta with n = (N_nonemb + c N_emb) / 1e6 at D/N = 20, plus seed noise. Needs numpy.
"""
import argparse, csv, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E_G = {8192: 2.05, 32768: 2.12, 50432: 2.18}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--c", type=float, default=0.4)
    ap.add_argument("--A", type=float, default=3.2)
    ap.add_argument("--alpha", type=float, default=0.33)
    ap.add_argument("--B", type=float, default=0.0)
    ap.add_argument("--beta", type=float, default=1.1)
    ap.add_argument("--sd", type=float, default=0.006, help="per-seed noise sd (nats)")
    ap.add_argument("--phase2", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    rows = list(csv.DictReader(open(os.path.join(HERE, "..", "dm4_embedding_ladder", "runs.csv"))))
    k = 0
    for r in rows:
        if r["run"] != "const" or r["tokenizer"] == "own-bpe" and int(r["vocab"]) == 50432:
            continue
        if r["phase"] == "2" and not a.phase2:
            continue
        ne, emb, V = float(r["N_nonemb"]), float(r["N_emb"]), int(r["vocab"])
        n = (ne + a.c * emb) / 1e6
        y = E_G[V] + a.A * n ** -a.alpha + a.B * n ** -a.beta + rng.normal(0, a.sd)
        meta = dict(args=dict(index=r["array_index"], width=r["width"], vocab_name="neox" if r["tokenizer"] == "neox" else "bpe",
                              tie=r["tie"], seed=r["seed"], lr=r["lr"]), V=V, tied=r["tie"] == "tied", N_nonemb=ne, N_emb=emb)
        res = dict(meta=meta, gpu_seconds=1.0, done=["const"],
                   evals=[dict(kind="const", tpp=20, y=float(y)), dict(kind="const", tpp=10, y=float(y) + 0.1)])
        d = os.path.join(a.out, f"run{r['array_index']}")
        os.makedirs(d, exist_ok=True)
        json.dump(res, open(os.path.join(d, "result.json"), "w"))
        k += 1
    print(f"wrote {k} runs to {a.out} (c={a.c}, A={a.A}, alpha={a.alpha}, B={a.B}, beta={a.beta})")


if __name__ == "__main__":
    main()
