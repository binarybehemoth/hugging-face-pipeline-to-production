"""Figure for 42.4: peak GPU memory of one DistilBERT training step
(float32, AdamW) against the examples per optimizer step, at 128 and
256 tokens, with the two accumulated runs and the memory cap. Reads
work/ch42/batch.json written by s4_batch.py (run it first on a GPU)
and draws images/charts/ch42-batch-memory.png on the CPU."""
import json

from lantern import plots, work

saved = json.loads(work("ch42/batch.json").read_text())
cap, runs = saved["cap"], saved["runs"]
fig, ax = plots.fig(height=2.3)
styles = {128: ("#000000", "-", "o"), 256: ("#666666", "--", "s")}
for tokens, (ink, line, mark) in styles.items():
    ok = [r for r in runs if r["tokens"] == tokens
          and r["accum"] == 1 and r["peak MB"] != "OOM"]
    oom = [r for r in runs if r["tokens"] == tokens
           and r["peak MB"] == "OOM"]
    xs = [r["batch"] for r in ok]
    ys = [r["peak MB"] for r in ok]
    ax.plot(xs, ys, color=ink, linestyle=line, marker=mark,
            markersize=4, label=f"{tokens} tokens")
    for r in oom:
        ax.plot([xs[-1], r["batch"]], [ys[-1], cap], color=ink,
                linestyle=":", linewidth=0.8)
        ax.plot(r["batch"], cap, marker="x", color=ink, markersize=6)
        ax.annotate("out of memory", (r["batch"], cap), xytext=(0, 6),
                    textcoords="offset points", ha="center",
                    fontsize=7.5)
acc = [r for r in runs if r["accum"] > 1]
ax.scatter([r["batch"] * r["accum"] for r in acc],
           [r["peak MB"] for r in acc], marker="D", s=22,
           facecolors="white", edgecolors="#000000", zorder=3,
           label="accumulated (64 = 16 x 4, 8 x 8)")
for r in acc:
    ax.annotate(f"{r['batch']} x {r['accum']}",
                (r["batch"] * r["accum"], r["peak MB"]),
                xytext=(6, -3), textcoords="offset points",
                fontsize=7.5)
ax.axhline(cap, color="#999999", linestyle="-.", linewidth=0.8)
ax.annotate(f"cap {cap:,.0f} MB", (2, cap), xytext=(0, -10),
            textcoords="offset points", fontsize=7.5)
ax.set_xlim(0, 72)
ax.set_ylim(0, 3700)
ax.set_xlabel("examples per optimizer step")
ax.set_ylabel("peak GPU memory (MB)")
ax.legend(loc="lower right")
plots.save(fig, 42, "batch-memory")
