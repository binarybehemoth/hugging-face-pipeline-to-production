"""Answer 3: the gateway of s7_proxy.py with a per-key limit of 20
requests a minute (HTTP 429 beyond it)."""
import os
import secrets
import threading
import time
from collections import Counter, defaultdict, deque

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from ch56.server import local_server

LIMIT, WINDOW = 20, 60.0
app = FastAPI(docs_url=None, openapi_url=None)
client = httpx.AsyncClient(base_url="http://127.0.0.1:21568",
                           timeout=None)
hits = defaultdict(deque)          # key -> times of recent requests


def allowed(key: bytes) -> bool:
    now, recent = time.monotonic(), hits[key]
    while recent and now - recent[0] > WINDOW:
        recent.popleft()
    if len(recent) >= LIMIT:
        return False
    recent.append(now)
    return True


@app.get("/v1/{path:path}")
@app.post("/v1/{path:path}")
async def forward(path: str, request: Request):
    got = request.headers.get("authorization", "").encode()
    keys = os.environ.get("LANTERN_KEYS", "").split(",")
    if not any(secrets.compare_digest(got, f"Bearer {k}".encode())
               for k in keys if k):
        return JSONResponse({"error": "invalid API key"},
                            status_code=401)
    if not allowed(got):
        return JSONResponse({"error": "too many requests"},
                            status_code=429,
                            headers={"Retry-After": "60"})
    upstream = client.build_request(
        request.method, "/v1/" + path,
        content=await request.body(),
        headers={"content-type": "application/json"})
    r = await client.send(upstream, stream=True)
    return StreamingResponse(
        r.aiter_raw(), status_code=r.status_code,
        media_type=r.headers.get("content-type"),
        background=BackgroundTask(r.aclose))


os.environ["LANTERN_KEYS"] = "desk-7f3a,app-91c2"
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
with local_server(MODEL, port=21568, device="cpu", dtype="float32"):
    proxy = uvicorn.Server(uvicorn.Config(
        app, host="127.0.0.1", port=21569, log_level="warning"))
    thread = threading.Thread(target=proxy.run)
    thread.start()
    while not proxy.started:
        time.sleep(0.1)
    codes = Counter()
    for _ in range(25):
        r = httpx.get("http://127.0.0.1:21569/v1/models",
                      headers={"Authorization": "Bearer desk-7f3a"})
        codes[r.status_code] += 1
    other = httpx.get("http://127.0.0.1:21569/v1/models",
                      headers={"Authorization": "Bearer app-91c2"})
    print("desk-7f3a, 25 requests:", dict(codes))
    print("app-91c2, its first request:", other.status_code)
    print("/docs:", httpx.get("http://127.0.0.1:21569/docs").status_code)
    proxy.should_exit = True
    thread.join()
