import json
import statistics
import threading
import time

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response

from ch53.gguf import ensure_gguf
from ch57.llama import llama_server
from lantern import data, show, work

UPSTREAM = "http://127.0.0.1:21672"           # llama serve
LOG = work("ch67/requests.jsonl")
app = FastAPI()


@app.middleware("http")
async def record(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    body = b"".join([c async for c in response.body_iterator])
    kind = response.headers.get("content-type", "")
    usage = {}
    if kind.startswith("application/json"):
        usage = json.loads(body).get("usage") or {}
    line = {"path": request.url.path,
            "status": response.status_code,
            "ms": round((time.perf_counter() - start) * 1000),
            "tokens_in": usage.get("prompt_tokens"),
            "tokens_out": usage.get("completion_tokens")}
    with LOG.open("a", encoding="utf-8") as f:    # no prompt text
        f.write(json.dumps(line) + "\n")
    return Response(body, response.status_code, media_type=kind)


@app.post("/v1/chat/completions")
async def chat(request: Request):
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.post(
            UPSTREAM + "/v1/chat/completions",
            content=await request.body(),
            headers={"content-type": "application/json"})
    return Response(r.content, r.status_code,
                    media_type=r.headers.get("content-type"))


LOG.unlink(missing_ok=True)
asks = [{"model": "lantern", "max_tokens": 96, "temperature": 0,
         "messages": c["messages"][:2]}
        for c in data.chats("test")[:3]]
asks.append({"model": "lantern", "max_tokens": "ten",   # a bad one
             "messages": [{"role": "user", "content": "Hi"}]})
with llama_server(ensure_gguf(), port=21672, gpu_layers=0,
                  args=["--metrics"]) as base:
    proxy = uvicorn.Server(uvicorn.Config(app, port=21673,
                                          log_level="warning"))
    threading.Thread(target=proxy.run, daemon=True).start()
    while not proxy.started:
        time.sleep(0.05)
    for body in asks:
        httpx.post("http://127.0.0.1:21673/v1/chat/completions",
                   json=body, timeout=120)
    proxy.should_exit = True
    meters = httpx.get(base + "/metrics").text.splitlines()
rows = [json.loads(x) for x in LOG.read_text().splitlines()]
show.table(rows)
ok = [r for r in rows if r["status"] == 200]
print(f"{len(rows)} requests, {len(rows) - len(ok)} error(s),",
      f"mean {statistics.mean(r['ms'] for r in ok):.0f} ms,",
      sum(r["tokens_out"] for r in ok), "tokens out")
for m in meters:                  # three of the server's counters
    if m.split()[0] in ("llamacpp:prompt_tokens_total",
                        "llamacpp:prompt_tokens_cached_total",
                        "llamacpp:tokens_predicted_total"):
        print(m)
