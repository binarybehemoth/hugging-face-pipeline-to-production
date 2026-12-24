"""Figure for 20.2: tokens per second by data type for
SmolLM2-360M-Instruct on the book's machine. Reads the measurements
that s2_dtypes.py (GPU) and s5_cpu.py (CPU) saved under work/ch20/
and draws images/charts/ch20-dtype-speed.png. Runs on the CPU in a
few seconds; run the two listings first."""
import json

from matplotlib.ticker import FuncFormatter

from lantern import plots, work

gpu = json.loads(work("ch20/dtypes_gpu.json").read_text())
cpu = json.loads(work("ch20/cpu.json").read_text())
types = ["float32", "bfloat16", "float16"]
series = {                    # gpu[t] = (forward, generation)
    "GPU, forward 8 x 256": [gpu[t][0] for t in types],
    "CPU, forward 1 x 128": [cpu[f"360M {t}"]["forward"]
                             for t in types],
    "GPU, generation": [gpu[t][1] for t in types],
    "CPU, generation": [cpu[f"360M {t}"]["generate"]
                        for t in types],
}
fig, ax = plots.fig(height=2.3)
groups = plots.bars(ax, types, series)
for group in groups:
    for bar in group:
        v = bar.get_height()
        ax.annotate(f"{v:,.0f}" if v >= 100 else f"{v:.1f}",
                    (bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.5)
ax.set_yscale("log")
ax.set_ylim(1, 20000)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.set_ylabel("tokens per second (log scale)")
ax.legend(ncols=1, loc="upper right")
plots.save(fig, 20, "dtype-speed")
