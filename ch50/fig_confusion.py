"""Figure 50.x: the router's confusion matrix on the 600 test tickets
(from the predictions saved by s2_classification.py)."""
import json

import numpy as np
from matplotlib.patches import Rectangle

import lantern
from ch50.metrics import report
from lantern import data, plots

gold = [r["label"] for r in data.tickets("test")]
pred = json.loads(
    lantern.work("ch50/test_predictions.json").read_text())
rep = report(gold, pred)
cm = np.array(rep["confusion"])
short = ["shipping", "returns", "refund", "defect", "product_q",
         "order_chg", "account", "other"]

fig, ax = plots.fig(height=2.4)
errors = cm.astype(float).copy()
np.fill_diagonal(errors, np.nan)          # shade the errors only
ax.imshow(errors, cmap="gray_r", vmin=0, vmax=10)
for i in range(8):
    for j in range(8):
        n = cm[i, j]
        if i == j:
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1,
                                   fill=False, lw=0.8))
            ax.text(j, i, str(n), ha="center", va="center",
                    fontsize=7.5, fontweight="bold")
        elif n:
            ax.text(j, i, str(n), ha="center", va="center",
                    fontsize=7.5,
                    color="white" if n >= 5 else "black")
ax.set_xticks(range(8), short, rotation=45, ha="right")
ax.set_yticks(range(8), short)
ax.set_xlabel("predicted")
ax.set_ylabel("true label")
ax.tick_params(length=0)
for side in ax.spines.values():
    side.set_visible(False)
ax.set_xticks(np.arange(-0.5, 8), minor=True)
ax.set_yticks(np.arange(-0.5, 8), minor=True)
ax.grid(which="minor", color="#cccccc", linewidth=0.5)
ax.grid(which="major", visible=False)
ax.tick_params(which="minor", length=0)
plots.save(fig, 50, "confusion")
