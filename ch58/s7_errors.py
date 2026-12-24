from huggingface_hub import InferenceClient
from huggingface_hub.errors import HfHubHTTPError

from ch56.server import local_server
from lantern import show

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
hi = [{"role": "user", "content": "Hi"}]

def attempt(client, **kwargs):
    try:
        client.chat_completion(hi, max_tokens=20, **kwargs)
    except HfHubHTTPError as e:
        print(type(e).__name__, e.response.status_code)
        print(" ", show.cut(e.response.json()["detail"], 62))
    except Exception as e:           # timeouts, network errors
        print(type(e).__name__, "| a TimeoutError:",
              isinstance(e, TimeoutError))

with local_server(MODEL, 21581, device="cpu",
                  dtype="float32") as base:
    client = InferenceClient(base_url=base)
    attempt(client, model="Qwen/Qwen3-0.6B")
    slow = InferenceClient(base_url=base, timeout=0.01)
    attempt(slow, model=MODEL)
    attempt(client, model=MODEL)     # fine
attempt(client, model=MODEL)         # the server has stopped
