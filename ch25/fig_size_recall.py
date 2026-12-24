"""Figure of 25.6: recall@5 against index size, from the rows that
s6_smaller.py and s6_matryoshka.py saved under lantern.work("ch25")."""
import json

import lantern
from lantern import plots

smaller = json.loads(lantern.work("ch25/smaller.json").read_text())
mrl = json.loads(lantern.work("ch25/matryoshka.json").read_text())


def kb(row):
    return int(row["bytes"].replace(",", "")) / 1024


def note(text, row, dx, dy, ha="left", color="black"):
    ax.annotate(text, (kb(row), row["recall@5"]), fontsize=7.5,
                xytext=(dx, dy), textcoords="offset points", ha=ha,
                color=color)


fig, ax = plots.fig(height=2.25)
sliced = smaller[:4]
ax.plot([kb(r) for r in sliced], [r["recall@5"] for r in sliced],
        color="black", linestyle="-", marker="o", markersize=4)
ax.plot([kb(r) for r in mrl], [r["recall@5"] for r in mrl],
        color="#666666", linestyle="--", marker="s", markersize=4)
for r, dims in zip(sliced, (384, 256, 128, 64)):
    note(str(dims), r, 5, -3)
for r in mrl:
    note(str(r["dimensions"]), r, 0, -11, ha="center", color="#333333")
note("all-MiniLM, first N dimensions", sliced[3], -6, -12, ha="right")
note("static MRL model, truncate_dim", mrl[1], 0, 8, ha="center",
     color="#333333")
int8, binary, best = smaller[4], smaller[5], smaller[6]
ax.scatter([kb(int8), kb(binary)],
           [int8["recall@5"], binary["recall@5"]],
           marker="^", s=22, color="black", zorder=3)
note("int8", int8, -5, 3, ha="right")
note("binary", binary, 6, -3)
ax.scatter([kb(best)], [best["recall@5"]], marker="*", s=70,
           facecolors="white", edgecolors="black", zorder=3)
note("binary top 40 + float rescoring", best, 7, -3)
ax.set_xscale("log")
ticks = [20, 50, 100, 200, 500, 1000, 2000]
ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
ax.minorticks_off()
ax.set_xlim(15, 2600)
ax.set_ylim(0.4, 0.86)
ax.set_xlabel("Index size for 416 passages (KB, log scale)")
ax.set_ylabel("Recall@5, 72 questions")
plots.save(fig, 25, "size-recall")
