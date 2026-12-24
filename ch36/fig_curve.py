"""Figure of 36.7: test accuracy against the number of labeled tickets.

Measured on the book's machine (GTX 1650, float32) on December 19, 2026:
distilbert/distilbert-base-uncased fine-tuned with Trainer for the same
190 optimizer steps of batch 32 on the first 100, 300, 1,000 and 2,000
shuffled training tickets (random.Random(0)), learning rate 5e-5, 55 to
64 s per run; TF-IDF (word 1-2 grams) + logistic regression on the same
subsets; both scored on the 600 test tickets. The zero-shot router of
Chapter 13 (no labels at all) scored 0.667 on the same test set.
"""
from lantern import plots

sizes = [100, 300, 1000, 2000]
tuned = [0.675, 0.785, 0.910, 0.920]
tfidf = [0.358, 0.530, 0.812, 0.872]

fig, ax = plots.fig(height=2.1)
plots.lines(ax, sizes, {"fine-tuned DistilBERT": tuned,
                        "TF-IDF + logistic regression": tfidf},
            labels="legend")
ax.axhline(0.667, color="#666666", linestyle=":", linewidth=1)
ax.text(2000, 0.645, "zero-shot, no labels (0.667)",
        ha="right", va="top", fontsize=7.5, color="#333333")
for x, y in zip(sizes, tuned):
    ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 5),
                textcoords="offset points", ha="center", fontsize=7.5)
for x, y in zip(sizes, tfidf):
    ax.annotate(f"{y:.2f}", (x, y), xytext=(0, -11),
                textcoords="offset points", ha="center", fontsize=7.5)
ax.set_xscale("log")
ax.set_xticks(sizes, [f"{s:,}" for s in sizes])
ax.minorticks_off()
ax.set_xlim(80, 2500)
ax.set_ylim(0.25, 1.0)
ax.set_xlabel("Labeled training tickets (log scale)")
ax.set_ylabel("Accuracy, 600 test tickets")
ax.legend(loc="lower right", fontsize=7.5)
plots.save(fig, 36, "learning-curve")
