import os

from huggingface_hub.utils import build_hf_headers

FAKE = "hf_NotARealToken"


def sends(label, **kwargs):
    auth = build_hf_headers(**kwargs).get("authorization", "")
    source = {"": "no token", f"Bearer {FAKE}": "HF_TOKEN"}
    print(f"{label:<29} -> {source.get(auth, 'the argument')}")


sends("nothing set")
os.environ["HF_TOKEN"] = FAKE
sends("HF_TOKEN set")
sends("HF_TOKEN set, token=False", token=False)
sends("HF_TOKEN set, token='hf_...'", token="hf_OtherPlaceholder")
