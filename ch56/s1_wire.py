import json
import time

import httpx

from ch56.server import local_server
from lantern import show

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
ask = [{"role": "user", "content": "How do I dry a wet tent?"}]
with local_server(MODEL, device="cpu", dtype="float32") as base:
    http = httpx.Client(base_url=base, timeout=120)
    reply = http.post("/v1/chat/completions", json={
        "model": MODEL, "messages": ask, "max_tokens": 30,
        "temperature": 0}).json()
    del reply["id"], reply["created"]    # they change every time
    show.say(json.dumps(reply))

    start = time.perf_counter()
    with http.stream("POST", "/v1/chat/completions", json={
            "model": MODEL, "messages": ask, "max_tokens": 30,
            "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}) as r:
        events = [(time.perf_counter() - start, line)
                  for line in r.iter_lines() if line]
    print(r.headers["content-type"], "|", len(events), "events")
    for seconds, line in events[:2] + events[-2:]:
        chunk = json.loads(line.removeprefix("data: "))
        part = chunk["choices"] or chunk["usage"]
        compact = json.dumps(part, separators=(",", ":"))
        print(f"{seconds:.1f}s", compact)

    def probe(label, path="/v1/chat/completions", headers=None,
              **extra):
        r = http.post(path, headers=headers, json={
            "model": MODEL, "messages": ask, "max_tokens": 30,
            "temperature": 0, **extra})
        answer = r.json()
        what = answer.get("detail") or [
            (c["finish_reason"], c["message"]["content"])
            for c in answer["choices"]]
        print(show.cut(f"{label:<12}{r.status_code} {what}", 66))

    probe("foo=1", foo=1)
    probe("other model", model="Qwen/Qwen3-0.6B")
    probe("JSON mode", response_format={"type": "json_object"})
    probe("n=2", n=2)
    probe('stop="tent"', stop=["tent"])
    probe("wrong key", headers={"Authorization": "Bearer xyz"})
    probe("embeddings", path="/v1/embeddings")
