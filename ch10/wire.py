"""Print the request a Hub call would send, and stop it."""
import json

from huggingface_hub import set_client_factory
from huggingface_hub.utils import httpx

from lantern import show


class NotSent(Exception):
    pass


def _print_and_stop(request):
    print(request.method, request.url.path)
    for line in request.content.decode().splitlines():
        show.say(json.dumps(json.loads(line)), indent="  ")
    raise NotSent


def dry(call, *args, **kwargs):
    set_client_factory(lambda: httpx.Client(
        transport=httpx.MockTransport(_print_and_stop)))
    try:
        call(*args, **kwargs)
    except NotSent:
        pass
