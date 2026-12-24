"""Answer to exercise 3 of Chapter 67: the middleware of s7_monitor.py
with the model's revision (for a GGUF file, the start of its SHA-256)
and a request id on every log line, the error line included (CPU)."""
import hashlib
import itertools
import json
import threading
import time

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response

from ch53.gguf import ensure_gguf
from ch57.llama import llama_server
from lantern import data, show, work

GGUF = ensure_gguf()
REVISION = hashlib.sha256(GGUF.read_bytes()).hexdigest()[:12]
UPSTREAM = "http://127.0.0.1:21674"
LOG = work("ch67/requests-ex3.jsonl")
app = FastAPI()
counter = itertools.count(1)


@app.middleware("http")
async def record(request: Request, call_next):
    start = time.perf_counter()
    seed = f"{next(counter)}-{time.time_ns()}"   # never the prompt
    request_id = hashlib.sha256(seed.encode()).hexdigest()[:12]
    response = await call_next(request)
    body = b"".join([c async for c in response.body_iterator])
    kind = response.headers.get("content-type", "")
    usage = {}
    if kind.startswith("application/json"):
        usage = json.loads(body).get("usage") or {}
    line = {"id": request_id, "revision": REVISION,
            "status": response.status_code,
            "ms": round((time.perf_counter() - start) * 1000),
            "tokens_out": usage.get("completion_tokens")}
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    headers = {"x-request-id": request_id}     # the client sees it too
    return Response(body, response.status_code, headers=headers,
                    media_type=kind)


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
asks.append({"model": "lantern", "max_tokens": "ten",
             "messages": [{"role": "user", "content": "Hi"}]})
with llama_server(GGUF, port=21674, gpu_layers=0) as base:
    proxy = uvicorn.Server(uvicorn.Config(app, port=21675,
                                          log_level="warning"))
    threading.Thread(target=proxy.run, daemon=True).start()
    while not proxy.started:
        time.sleep(0.05)
    for body in asks:
        r = httpx.post("http://127.0.0.1:21675/v1/chat/completions",
                       json=body, timeout=120)
        print("x-request-id:", r.headers["x-request-id"], r.status_code)
    proxy.should_exit = True
show.table([json.loads(x) for x in LOG.read_text().splitlines()])
