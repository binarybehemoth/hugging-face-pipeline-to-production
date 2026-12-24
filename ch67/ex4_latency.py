"""Answer to exercise 4 of Chapter 67: a timestamp on every log line,
40 test questions through the proxy at 4 clients with load_test, and
p50 / p95 latency per 10-second window, plotted with lantern.plots
(llama serve on the CPU; the chart goes to work/ch67/, not the book)."""
import json
import statistics
import threading
import time

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response

from ch53.gguf import ensure_gguf
from ch57.llama import llama_server
from ch57.load import load_test
from lantern import data, plots, show, work

UPSTREAM = "http://127.0.0.1:21676"
LOG = work("ch67/requests-ex4.jsonl")
app = FastAPI()


@app.middleware("http")
async def record(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    body = b"".join([c async for c in response.body_iterator])
    line = {"ts": round(time.time(), 3), "status": response.status_code,
            "ms": round((time.perf_counter() - start) * 1000)}
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    return Response(body, response.status_code,
                    media_type=response.headers.get("content-type"))


@app.post("/v1/chat/completions")
async def chat(request: Request):
    async with httpx.AsyncClient(timeout=300) as client:
        r = await client.post(
            UPSTREAM + "/v1/chat/completions",
            content=await request.body(),
            headers={"content-type": "application/json"})
    return Response(r.content, r.status_code,
                    media_type=r.headers.get("content-type"))


LOG.unlink(missing_ok=True)
bodies = [{"model": "lantern", "max_tokens": 96, "temperature": 0,
           "messages": c["messages"][:2]}
          for c in data.chats("test")[:40]]
with llama_server(ensure_gguf(), port=21676, gpu_layers=0) as base:
    proxy = uvicorn.Server(uvicorn.Config(app, port=21677,
                                          log_level="warning"))
    threading.Thread(target=proxy.run, daemon=True).start()
    while not proxy.started:
        time.sleep(0.05)
    load_test("http://127.0.0.1:21677/v1/chat/completions", bodies,
              concurrency=4, warmup=0)
    proxy.should_exit = True

rows = [json.loads(x) for x in LOG.read_text().splitlines()]
t0 = min(r["ts"] for r in rows)
windows = {}
for r in rows:                     # a request counts where it ended
    windows.setdefault(int((r["ts"] - t0) // 10), []).append(r["ms"])
table = []
for w, ms in sorted(windows.items()):
    q = statistics.quantiles(ms, n=100, method="inclusive") \
        if len(ms) > 1 else [ms[0]] * 99
    table.append({"window s": f"{w * 10}-{w * 10 + 10}", "n": len(ms),
                  "p50 ms": round(q[49]), "p95 ms": round(q[94])})
show.table(table)
fig, ax = plots.fig(height=2.2)
x = [w * 10 + 5 for w in sorted(windows)]
plots.lines(ax, x, {"p50": [r["p50 ms"] for r in table],
                    "p95": [r["p95 ms"] for r in table]})
ax.set_xlabel("seconds since the first request")
ax.set_ylabel("latency, ms")
fig.savefig(work("ch67/ex4-latency.png"), dpi=300)
print("saved work/ch67/ex4-latency.png")
