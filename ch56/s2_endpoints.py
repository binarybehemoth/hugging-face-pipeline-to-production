import httpx

from ch56.server import local_server
from lantern import show

SMALL = "HuggingFaceTB/SmolLM2-360M-Instruct"
ticket = ("My tent pole snapped on the first night. "
          "Order LL-48213. Please send a replacement!")
with local_server(device="cpu", dtype="float32") as base:
    c = httpx.Client(base_url=base, timeout=300)  # none pinned
    r = c.post("/v1/completions", json={
        "model": SMALL, "prompt": "Larch & Lantern sells",
        "max_tokens": 10, "temperature": 0}).json()
    print("/v1/completions", repr(r["choices"][0]["text"]))
    r = c.post("/v1/responses", json={
        "model": SMALL, "max_output_tokens": 20, "temperature": 0,
        "input": "Name one item to pack for a hike."}).json()
    show.say(f"/v1/responses {r['output'][0]['type']}: "
             f"{r['output'][0]['content'][0]['text']!r}")
    r = c.post("/v1/systemone", json={
        "model": "Qwen/Qwen3-0.6B", "state": ticket,
        "questions": {"broken": {"type": "noul", "instructions":
                      "Is the customer reporting a broken item?"}}})
    show.say(f"/v1/systemone {r.json()}")
