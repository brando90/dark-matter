"""Generate jobs.tsv for Experiment 29: 48 matched D/N_nonemb=20 runs (largest widths first)."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
REF_V = 50432

WIDTH_SPECS = [
    # (width, depth, N_nonemb, lr, bs, beta2) — exact 5-width E5 Phase-1 paired grid (40 runs)
    (320, 9, 12533760, 0.0074, 64, 0.99),
    (288, 8, 7962624, 0.0080, 56, 0.99),
    (224, 6, 4300800, 0.0090, 44, 0.99),
    (160, 5, 1740800, 0.0105, 32, 0.99),
    (128, 4, 1048576, 0.0115, 28, 0.99),
]

VOCABS = ["neox", "bpe8k"]
TIES = ["untied", "tied"]
SEEDS = [0, 1]


def main() -> None:
    lines = ["job_id\twidth\tdepth\tn_nonemb\ttpp\tlr\tbs\tbeta2\twarmup_tokens\tvocab\ttie\tseed"]
    # Put one tiny w128 smoke job first so we get immediate verification within 1 minute,
    # then all remaining jobs largest-width-first for optimal load balancing across 8 GPUs.
    rows = []
    for w, d, n_ne, lr, bs, b2 in WIDTH_SPECS:
        n_ref = n_ne + REF_V * w
        tpp = 20.0 * n_ne / n_ref
        for v in VOCABS:
            for t in TIES:
                for s in SEEDS:
                    jid = f"w{w}_{v}_{t}_s{s}"
                    rows.append((jid, w, d, n_ne, f"{tpp:.10f}", f"{lr}", bs, f"{b2}", n_ne, v, t, s))

    # Move w128_neox_untied_s0 to index 0 for immediate fast smoke verification
    smoke_idx = next(i for i, r in enumerate(rows) if r[0] == "w128_neox_untied_s0")
    smoke_row = rows.pop(smoke_idx)
    rows.insert(0, smoke_row)

    for r in rows:
        lines.append("\t".join(str(x) for x in r))

    out = HERE / "jobs.tsv"
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(rows)} jobs to {out}")


if __name__ == "__main__":
    main()
