import functools
import time

import httpx2
from huggingface_hub import InferenceClient
from huggingface_hub.errors import HfHubHTTPError

from ch56.server import local_server

RETRY_STATUS = {429, 500, 502, 503, 504}

def retried(attempts=4, first_wait=1.0):
    """Retry timeouts, network errors, 429 and 5xx with backoff."""
    def wrap(call):
        @functools.wraps(call)
        def inner(*args, **kwargs):
            for i in range(attempts):
                try:
                    return call(*args, **kwargs)
                except HfHubHTTPError as e:
                    status = e.response.status_code
                    if status not in RETRY_STATUS or i == attempts - 1:
                        raise
                    wait = float(e.response.headers.get(
                        "retry-after", first_wait * 2 ** i))
                except (TimeoutError, httpx2.NetworkError):
                    if i == attempts - 1:
                        raise
                    wait = first_wait * 2 ** i
                print(f"  attempt {i + 1} failed, waiting {wait:.0f} s")
                time.sleep(wait)
        return inner
    return wrap

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"

@retried(attempts=3)
def ask(client, model):
    out = client.chat_completion([{"role": "user", "content": "Hi"}],
                                 model=model, max_tokens=10)
    return out.choices[0].message.content

with local_server(MODEL, 21585, device="cpu",
                  dtype="float32") as base:
    client = InferenceClient(base_url=base)
    print("answer:", ask(client, MODEL))
    try:
        ask(client, "Qwen/Qwen3-0.6B")         # a 400: no retry
    except HfHubHTTPError as e:
        print("not retried:", e.response.status_code)
try:
    ask(client, MODEL)                          # the server is gone
except Exception as e:
    print("gave up:", type(e).__name__)
