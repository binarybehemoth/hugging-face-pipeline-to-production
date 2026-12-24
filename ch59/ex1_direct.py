"""Exercise 1: call the handler directly, as the toolkit does."""
import json
import time

from ch38.router import ensure_router
from handler import EndpointHandler
from lantern import show

t = time.perf_counter()
handler = EndpointHandler(path=str(ensure_router()))
print(f"__init__: {time.perf_counter() - t:.1f} s on",
      handler.clf.device)
bodies = [
    {"inputs": ["Where is LL-48213?",
                "Please cancel LL-48201 before it ships.",
                "The zipper on my new jacket broke."]},
    {"inputs": "My tent pole snapped on the first night.",
     "parameters": {"top_k": 2}},
    {"inputs": 42},
]
for body in bodies:
    t = time.perf_counter()
    try:
        out = handler(body)
    except ValueError as e:   # the toolkit: 400 {"error": ...}
        out = {"error": str(e)}
    print(f"{(time.perf_counter() - t) * 1000:.0f} ms:")
    show.say(json.dumps(out), indent="  ")
