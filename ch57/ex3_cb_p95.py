"""Exercise 3: p95 latency of transformers serve with continuous batching
at concurrency 1, 4 and 8 (GPU), plotted with lantern.plots."""
from ch56.server import local_server
from ch57.load import load_test
from lantern import plots, work

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
QUESTIONS = [
    "How do I clean a down sleeping bag?",
    "What should I check before a winter hike?",
    "How do I waterproof hiking boots?",
    "How do I pick a tent for two people?",
    "What is a good first aid kit for a day hike?",
    "How do I store a camping stove?",
    "How should I layer clothes for skiing?",
    "How do I choose trekking poles?"]
bodies = [{"model": MODEL, "max_tokens": 64, "temperature": 0,
           "messages": [{"role": "user", "content": q}]}
          for q in QUESTIONS * 2]                     # 16 requests
BATCHING = ["--continuous-batching", "--cb-max-batch-tokens", "1024"]

levels, p95, p50 = [1, 4, 8], [], []
with local_server(MODEL, port=21578, extra_args=BATCHING) as base:
    for n in levels:
        s = load_test(base + "/v1/chat/completions", bodies,
                      concurrency=n)
        tokens = sum(r["usage"]["completion_tokens"]
                     for r in s["replies"])
        p95.append(s["p95_ms"] / 1000)
        p50.append(s["p50_ms"] / 1000)
        print(f"concurrency {n}: {tokens / s['wall_s']:5.1f} tok/s,"
              f" p50 {p50[-1]:4.1f} s, p95 {p95[-1]:4.1f} s,"
              f" errors {s['errors']}")

fig, ax = plots.fig(height=2.2)
plots.lines(ax, levels, {"p95": p95, "p50": p50})
ax.set_xlabel("concurrent clients")
ax.set_ylabel("latency (s)")
ax.set_xticks(levels)
out = work("ch57/ex3-p95.png")
fig.savefig(out, dpi=300, facecolor="white")
print("saved", out.name)
