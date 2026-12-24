import json

from huggingface_hub import InferenceClient, set_client_factory
from huggingface_hub.utils import httpx

from ch38.router import ensure_router
from handler import EndpointHandler
from lantern import show

handler = EndpointHandler(path=str(ensure_router()))


def toolkit(request):    # stands in for network and toolkit
    body = json.loads(request.content)
    show.say(request.method + " " + request.url.path + " "
             + json.dumps(body))
    return httpx.Response(200, json=handler(body))


set_client_factory(lambda: httpx.Client(
    transport=httpx.MockTransport(toolkit)))
client = InferenceClient(
    model="https://ticket-router.example.cloud")   # endpoint.url
out = client.text_classification(
    "Can I swap the boots for a bigger size?", top_k=2)
print([(r.label, r.score) for r in out])
