"""Figure: training loss, validation loss and macro-F1 of
the router run of 38.6, read from the saved trainer_state.json."""
import json

import lantern
from lantern import plots

state = json.loads(
    (lantern.work("ch38/ticket-router") / "trainer_state.json")
    .read_text())
train = [h for h in state["log_history"] if "loss" in h]
evals = [h for h in state["log_history"] if "eval_loss" in h]
series = [
    ("training loss", [h["step"] for h in train],
     [h["loss"] for h in train]),
    ("validation loss", [h["step"] for h in evals],
     [h["eval_loss"] for h in evals]),
    ("validation macro-F1", [h["step"] for h in evals],
     [h["eval_macro_f1"] for h in evals]),
]
fig, ax = plots.fig(height=2.2)
for i, (name, xs, ys) in enumerate(series):
    ax.plot(xs, ys, color=plots.INKS[i],
            linestyle=plots.STYLES[i],
            marker=plots.MARKERS[i], markersize=4,
            markerfacecolor="white" if i % 2 else plots.INKS[i],
            label=name, clip_on=False)
for epoch_end in (63, 126):
    ax.axvline(epoch_end, color="#bbbbbb", linewidth=0.6,
               zorder=0)
ax.set_xlim(0, 195)
ax.set_ylim(0, 2.2)
ax.set_xlabel("training step (63 steps = one epoch of 2,000"
              " tickets)")
ax.set_ylabel("loss, or macro-F1")
ax.legend(loc="upper right")
plots.save(fig, 38, "curve")
