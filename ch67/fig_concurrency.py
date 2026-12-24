"""Figure for 67.3: total tokens per second and p95 latency against
the number of clients, llama.cpp serving the Chapter 46 assistant
(Q4_K_M) on the GTX 1650 with 4 and with 16 slots. Reads the rows
that s3_concurrency.py saved in work/ch67/concurrency.json and draws
images/charts/ch67-concurrency.png (CPU, a second)."""
import json

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from lantern import plots, work

rows = json.loads(work("ch67/concurrency.json").read_text())
clients = sorted({r["clients"] for r in rows})


def series(key):
    return {f"{s} slots": [r[key] for r in rows if r["slots"] == s]
            for s in (4, 16)}


plots.style()
fig = Figure(figsize=(4.1, 2.3), layout="constrained")
FigureCanvasAgg(fig)
left, right = fig.subplots(1, 2)
plots.lines(left, clients, series("tok/s"), labels="legend")
left.set_title("all clients, tokens/s")
left.set_ylim(0, 360)
plots.lines(right, clients, series("p95 s"), labels="legend")
right.set_title("p95 latency, seconds")
right.set_ylim(0, 2.4)
for ax in (left, right):
    ax.set_xscale("log", base=2)
    ax.set_xticks(clients, [str(c) for c in clients])
    ax.set_xlabel("clients at once")
plots.save(fig, 67, "concurrency")
