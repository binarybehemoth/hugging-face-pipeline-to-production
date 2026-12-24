import os
import secrets

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

UPSTREAM = os.environ.get("UPSTREAM", "http://127.0.0.1:21564")
app = FastAPI(title="Larch & Lantern model gateway")
client = httpx.AsyncClient(base_url=UPSTREAM, timeout=None)


@app.get("/v1/{path:path}")
@app.post("/v1/{path:path}")
async def forward(path: str, request: Request):
    """Check the key, then pass the request on, streaming."""
    got = request.headers.get("authorization", "").encode()
    keys = os.environ.get("LANTERN_KEYS", "").split(",")
    if not any(secrets.compare_digest(got, f"Bearer {k}".encode())
               for k in keys if k):          # "" is never a key
        return JSONResponse({"error": "invalid API key"},
                            status_code=401)
    upstream = client.build_request(
        request.method, "/v1/" + path,
        content=await request.body(),
        headers={"content-type": "application/json"})
    r = await client.send(upstream, stream=True)
    return StreamingResponse(
        r.aiter_raw(), status_code=r.status_code,
        media_type=r.headers.get("content-type"),
        background=BackgroundTask(r.aclose))
