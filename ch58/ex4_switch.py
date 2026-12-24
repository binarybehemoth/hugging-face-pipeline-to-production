import contextlib
import os

from huggingface_hub import InferenceClient

from ch56.server import local_server
from lantern import show

LOCAL = "HuggingFaceTB/SmolLM2-135M-Instruct"

@contextlib.contextmanager
def endpoint():
    """The router (or any server) from the environment, else local."""
    if os.environ.get("BASE_URL") or os.environ.get("MODEL"):
        url = os.environ.get("BASE_URL")    # None: the router
        yield InferenceClient(base_url=url), os.environ["MODEL"]
    else:
        with local_server(LOCAL, 21586, device="cpu",
                          dtype="float32") as base:
            yield InferenceClient(base_url=base), LOCAL

with endpoint() as (client, model):
    out = client.chat_completion(
        [{"role": "user", "content": "Name one tent stake material."}],
        model=model, max_tokens=40, temperature=0)
    print("model:", model)
    show.say(show.safe(out.choices[0].message.content))
