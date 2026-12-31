"""Vector appendix figure. Plot only registered quantities from out/summary.json."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE.parents[1]/"latex/icml2027_dark_matter/figures/fig_exp41.pdf"
mpl.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": "#1d2939",
                     "axes.edgecolor": "#8191a1", "axes.linewidth": .65,
                     "xtick.major.size": 0, "ytick.major.size": 0})
s = json.loads((HERE/"out/summary.json").read_text())
fig, (a, b) = plt.subplots(1, 2, figsize=(6.78, 2.35), layout="constrained")
labels = [f"{z['body']/1e6:.1f}" for z in s["ladder"][-4:]]
y = np.arange(4)
ink, blue, orange = "#203449", "#006478", "#b64315"
for ax in (a, b):
    ax.set_yticks(y, labels)
    ax.set_ylim(-.6, 3.6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e1e7ed", lw=.55)
    ax.axvline(0, color=ink, lw=.75, zorder=1)
a.set_ylabel("Body parameters (millions)")
a.set_title("A   Forecast error", loc="left", fontsize=9, weight="bold")
for key, marker, color, label, shift in [("body", "o", blue, "Body only", .09),
                                        ("full", "s", orange, "With embeddings", -.09)]:
    values = s["forecast"][key]["error"]
    a.hlines(y+shift, 0, values, color=color, lw=1.2)
    a.plot(values, y+shift, marker, color=color, ms=4, label=label)
a.margins(x=.12)
a.set_xlabel("Predicted minus observed loss (nats)")
a.legend(loc="lower center", bbox_to_anchor=(.5, -.38), ncol=2, frameon=False, handlelength=1)
b.set_title("B   Within-checkpoint differences", loc="left", fontsize=9, weight="bold")
b.axvspan(-.03, .03, color="#e3f3ee", zorder=0)
b.vlines([-.03, .03], -.6, 3.6, color=blue, ls="--", lw=.8)
pairs = np.array(s["freshness"]["differences"])
for i in range(4):
    b.scatter(pairs[i], i+np.linspace(-.15, .15, 4), s=13, color="#788a9e", zorder=2,
              label="One pair" if i == 0 else None)
b.scatter(pairs.mean(1), y, s=24, marker="D", color=ink, label="Width mean", zorder=3)
b.set_xlim(min(-.04, pairs.min()-.01), max(.04, pairs.max()+.01))
b.set_xticks([-.03, 0, .03], ["−0.030", "0", "+0.030"])
b.set_xlabel("Fresh minus repeated loss (nats)")
b.legend(loc="lower center", bbox_to_anchor=(.5, -.38), ncol=2, frameon=False, handlelength=1)
fig.savefig(FIG, bbox_inches="tight", pad_inches=.04, metadata={"CreationDate": None, "ModDate": None})
