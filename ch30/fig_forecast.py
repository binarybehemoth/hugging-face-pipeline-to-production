"""Figure of 30.2: the daily orders, the 28-day Chronos-Bolt forecast and
its 10-90 band, from the rows s2_chronos.py saved under lantern.work."""
import json

import numpy as np

import lantern
from lantern import plots

d = json.loads(lantern.work("ch30/forecast.json").read_text())["orders/day"]
hist = np.array(d["history"])
truth = np.array(d["truth"])
low, mid, high = (np.array(d[k]) for k in ("low", "mid", "high"))
x_hist = np.arange(-len(hist), 0)
x_fut = np.arange(len(truth))

fig, ax = plots.fig(height=2.05)
ax.fill_between(x_fut, low, high, color="#dddddd", linewidth=0,
                label="10-90% band")
ax.plot(x_hist, hist, color="black", linewidth=0.9, marker="",
        linestyle="-")
ax.plot(x_fut, truth, color="black", linewidth=0.9, linestyle="-",
        marker="o", markersize=2.4, label="actual")
ax.plot(x_fut, mid, color="#555555", linewidth=1.1, linestyle="--",
        marker="s", markersize=2.4, label="median forecast")
ax.axvline(-0.5, color="#999999", linewidth=0.8, linestyle=":")
trans = ax.get_xaxis_transform()
ax.text(-len(hist) + 1, 0.95, "history", fontsize=7.5, transform=trans)
ax.text(1, 0.58, "forecast", fontsize=7.5, transform=trans)
ax.set_xlabel("Day (0 = the first forecast step)")
ax.set_ylabel("Orders per day")
ax.set_xlim(-len(hist), len(truth) - 1)
ax.set_ylim(120, 365)
ax.legend(fontsize=7.5, loc="upper right", frameon=False,
          handlelength=2.4, borderaxespad=0.1)
plots.save(fig, 30, "orders-forecast")
