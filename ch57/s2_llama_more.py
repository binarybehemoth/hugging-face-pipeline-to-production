import json

import httpx

from ch53.gguf import ensure_gguf
from ch57.llama import llama_server

SCHEMA = {"type": "object", "required": ["intent", "order_id"],
          "properties": {
              "intent": {"enum": ["shipping", "returns", "refund",
                                  "defect", "other"]},
              "order_id": {"type": ["string", "null"]}}}
body = {"model": "lantern", "temperature": 0, "max_tokens": 60,
        "messages": [{"role": "user", "content":
                      "Classify: my tent pole snapped on LL-48213"}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "ticket", "schema": SCHEMA, "strict": True}}}
KEY = {"Authorization": "Bearer sk-larch-demo"}

with llama_server(ensure_gguf(), port=21571,
                  args=["--api-key", "sk-larch-demo"]) as base:
    url = base + "/v1/chat/completions"
    r = httpx.post(url, json=body, timeout=60)
    print("no key:", r.status_code, r.json()["error"]["message"])
    print("/health:", httpx.get(base + "/health").status_code)
    r = httpx.post(url, json=body, headers=KEY, timeout=60)
    reply = r.json()["choices"][0]["message"]["content"]
    print("JSON:", json.loads(reply))
    with httpx.stream("POST", url, headers=KEY, timeout=60,
                      json=body | {"stream": True}) as s:
        lines = [x for x in s.iter_lines() if x]
    print("stream:", len(lines), "events, last:", lines[-1])
    r = httpx.get(base + "/metrics", headers=KEY)
    print("/metrics:", r.status_code, r.json()["error"]["message"]
          .split(". ")[-1])
