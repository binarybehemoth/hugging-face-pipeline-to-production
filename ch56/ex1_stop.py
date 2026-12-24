"""Answer 1: a stop string with a short and a long token budget."""
import httpx

from ch56.server import local_server

MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
ask = [{"role": "user", "content": "How do I dry a wet tent?"}]
with local_server(MODEL, port=21566, device="cpu",
                  dtype="float32") as base:
    for budget in (5, 60):
        r = httpx.post(base + "/v1/chat/completions", timeout=120,
                       json={"model": MODEL, "messages": ask,
                             "max_tokens": budget, "temperature": 0,
                             "stop": ["."]}).json()
        choice = r["choices"][0]
        print(budget, choice["finish_reason"],
              r["usage"]["completion_tokens"],
              repr(choice["message"]["content"]))
