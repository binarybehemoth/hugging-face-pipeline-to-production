"""Figure for 46.7.2 and 46.10: training loss (every 25 optimizer
steps) and validation loss (end of each epoch) of the assistant's SFT
run. Reads work/ch46/assistant-adapter/trainer_state.json, written by
s7_train.py (run it first on a GPU), and draws
images/charts/ch46-sft-loss.png on the CPU."""
import json

from lantern import plots, work

state = json.loads(
    work("ch46/assistant-adapter/trainer_state.json").read_text())
logs = state["log_history"]
train = [(h["step"], h["loss"]) for h in logs if "loss" in h]
evals = [(h["step"], h["eval_loss"]) for h in logs if "eval_loss" in h]
fig, ax = plots.fig(height=2.0)
ax.plot([s for s, _ in train], [v for _, v in train], color="#000000",
        linestyle="-", marker="o", markersize=4,
        label="training loss (25-step mean)")
ax.plot([s for s, _ in evals], [v for _, v in evals], color="#666666",
        linestyle="--", marker="s", markersize=5,
        markerfacecolor="white", label="validation loss (100 chats)")
for step, value in evals:
    ax.annotate(f"{value:.3f}", (step, value), xytext=(-4, 7),
                textcoords="offset points", ha="right", fontsize=7.5)
half = state["global_step"] / 2
ax.axvline(half, color="#999999", linestyle=":", linewidth=0.8)
ax.annotate("end of epoch 1", (half, 2.3), xytext=(-4, 0),
            textcoords="offset points", ha="right", fontsize=7.5)
ax.set_xlim(0, state["global_step"] + 5)
ax.set_xlabel("optimizer step (8 chats each)")
ax.set_ylabel("loss (assistant tokens)")
ax.legend(loc="upper right")
plots.save(fig, 46, "sft-loss")
