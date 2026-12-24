"""Figure 52.1: quality against bits per weight, from s9_trade.py."""
import json

import lantern
from lantern import plots

rows = json.loads(lantern.work("ch52/trade.json").read_text())
kinds = ["nf4", "int8", "bf16"]                 # 4, 8, 16 bits
series = {}
for model in dict.fromkeys(r[0] for r in rows):
    got = {r[1]: float(r[6]) for r in rows if r[0] == model}
    series[model] = [got.get(k, float("nan")) for k in kinds]
    print(model, series[model])

plots.style()
fig, ax = plots.fig(height=2.1)
plots.lines(ax, [0, 1, 2], series, labels="legend")
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["4 bits (NF4)", "8 bits (int8)",
                    "16 bits (bfloat16)"])
ax.set_xlim(-0.2, 2.2)
ax.text(2, series["SmolLM2-1.7B"][1], "1.7B in 16-bit:\ndoes not fit",
        ha="center", va="bottom", fontsize=7.5, color="#666")
ax.set_ylabel("bits per character (lower is better)")
ax.legend(loc="center", bbox_to_anchor=(0.62, 0.38))
ax.set_xlabel("bits per weight")
plots.save(fig, 52, "quality-bits")
