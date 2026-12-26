"""Generate randomized job manifest jobs.tsv for Experiment 31 (12 runs: 6 Part 31A + 6 Part 31B)."""
from __future__ import annotations

import random
from pathlib import Path

HERE = Path(__file__).resolve().parent

SPECS = {
    128: (4, 0.0115, 28, 0.99),
    160: (5, 0.0105, 32, 0.99),
    224: (6, 0.0090, 44, 0.99),
}


def main() -> None:
    # Part 31A: Same-hardware randomized dual-D intervention (D = 20 vs 60 N_nonemb)
    part_a = []
    for w, vocab in [(128, "bpe8k"), (160, "bpe8k"), (128, "neox")]:
        d, lr, bs, b2 = SPECS[w]
        micro = 4 if vocab == "bpe8k" else 2
        for d_mult in (20, 60):
            jid = f"p31a_w{w}_{vocab}_untied_d{d_mult}"
            part_a.append((jid, "dense", w, d, vocab, "untied", d_mult, lr, bs, b2, 0, micro))
    # Pseudorandomize execution order of Part 31A with fixed preregistered seed
    random.Random(20261231).shuffle(part_a)

    # Part 31B: Second architecture family (Sparse MoE 4-expert top-2), w in {128, 160, 224} x {tied, untied}
    part_b = []
    for w in (128, 160, 224):
        d, lr, bs, b2 = SPECS[w]
        for tie in ("tied", "untied"):
            jid = f"p31b_moe_w{w}_neox_{tie}_d20"
            part_b.append((jid, "moe", w, d, "neox", tie, 20, lr, bs, b2, 0, 2))
    random.Random(20261232).shuffle(part_b)

    # Put fastest smoke job first (w128 bpe8k d20) for immediate launch verification
    rows = part_a + part_b
    lines = ["job_id\tarch\twidth\tdepth\tvocab\ttie\td_mult\tlr\tbs\tbeta2\tseed\tmicro_bs"]
    for r in rows:
        lines.append("\t".join(str(x) for x in r))
    out = HERE / "jobs.tsv"
    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(rows)} randomized jobs to {out}")


if __name__ == "__main__":
    main()
