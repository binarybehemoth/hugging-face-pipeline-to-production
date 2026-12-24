import json
import statistics

from ch53.gguf import ensure_gguf
from ch57.llama import llama_server
from ch57.load import load_test
from lantern import data, show, work

bodies = [{"model": "lantern", "max_tokens": 96, "temperature": 0,
           "messages": c["messages"][:2]}   # system + question
          for c in data.chats("test")[:64]]
rows = []
for slots in (4, 16):
    with llama_server(ensure_gguf(), port=21671, ctx_size=8192,
                      args=["-np", str(slots)]) as base:
        url = base + "/v1/chat/completions"
        for n in (1, 2, 4, 8, 16):
            s = load_test(url, bodies, concurrency=n)
            out = [r["usage"]["completion_tokens"]
                   for r in s["replies"]]
            t = [r["timings"] for r in s["replies"]]
            rows.append({
                "slots": slots, "clients": n,
                "req/s": s["req_per_s"],
                "tok/s": round(sum(out) / s["wall_s"]),
                "each": round(statistics.mean(
                    x["predicted_per_second"] for x in t)),
                "prefill": round(statistics.mean(
                    x["prompt_ms"] for x in t)),
                "p95 s": s["p95_ms"] / 1000,
                "in flight": s["req_per_s"] * s["mean_ms"] / 1e3})
show.table(rows, floats=2)
work("ch67/concurrency.json").write_text(json.dumps(rows))
