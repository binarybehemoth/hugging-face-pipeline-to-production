import json
import time
from collections import Counter

import httpx

from ch56.server import local_server
from lantern import show

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"


def statuses(c):
    models = c.get("/v1/models").json()["data"]
    return dict(Counter(m["status"]["value"] for m in models))


with local_server(device="cpu", dtype="float32",
                  extra_args=["--model-timeout", "15"]) as base:
    c = httpx.Client(base_url=base, timeout=300)
    print("before:", statuses(c))
    start = time.perf_counter()
    with c.stream("POST", "/load_model", json={"model": MODEL}) as r:
        events = [json.loads(line.removeprefix("data: "))
                  for line in r.iter_lines() if line]
    stages = Counter(e.get("stage", e["status"]) for e in events)
    show.say(f"/load_model: {len(events)} events in "
             f"{time.perf_counter() - start:.0f} s: {dict(stages)}")
    show.say(f"last event: {events[-1]}")
    print("after loading:", statuses(c))
    time.sleep(20)                     # idle longer than 15 s
    print("after 20 idle seconds:", statuses(c))
    print("/reset", c.post("/reset").json())
