"""Figure 51.1: ARC-Easy accuracy by scoring rule, 95% CIs."""
import json

import lantern
from ch50.metrics import bootstrap_ci
from lantern import plots

runs = json.loads(lantern.work("ch51/arc.json").read_text())
names = {"HuggingFaceTB/SmolLM2-360M-Instruct": "SmolLM2-360M",
         "Qwen/Qwen3-0.6B": "Qwen3-0.6B"}
rules = ["sum", "mean", "letter"]
labels = ["sum of log-probs", "mean per token", "letter"]
values, intervals = {}, {}
for model_id, name in names.items():
    values[name], intervals[name] = [], []
    for rule in rules:
        hits = runs[model_id][rule]
        ci = bootstrap_ci([True] * len(hits), hits)
        values[name].append(ci["value"])
        intervals[name].append((ci["low"], ci["high"]))
        print(name, rule, round(ci["value"], 2),
              round(ci["low"], 2), round(ci["high"], 2))
fig, ax = plots.fig(height=2.2)
plots.bars(ax, labels, values, intervals=intervals,
           value_fmt="{:.2f}")
ax.axhline(0.25, color="#666666", linestyle=":", linewidth=1,
           label="chance")
ax.legend(loc="upper right", ncols=3, frameon=False)
ax.set_ylim(0, 1)
ax.set_ylabel("accuracy, 100 questions")
plots.save(fig, 51, "arc-rules")
