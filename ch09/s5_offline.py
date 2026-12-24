import os

os.environ["HF_HUB_OFFLINE"] = "1"          # before the imports

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub import snapshot_download
from transformers import AutoModel

import lantern

R = "HuggingFaceTB/SmolLM2-135M-Instruct"
cache = lantern.work("ch09/cache/hub")      # filled in 9.2, 9.3
calls = {
    "file never fetched": lambda: hf_hub_download(
        R, "merges.txt", cache_dir=cache),
    "snapshot, all files": lambda: snapshot_download(
        R, cache_dir=cache),
    "Hub API": lambda: HfApi().model_info(R),
    "AutoModel, cached": lambda: AutoModel.from_pretrained(
        "hf-internal-testing/tiny-random-bert", cache_dir=cache),
    "AutoModel, missing": lambda: AutoModel.from_pretrained(
        "openai-community/gpt2", cache_dir=cache),
}
for label, call in calls.items():
    try:
        call()
        print(f"{label:22} works")
    except OSError as e:                    # all of them are
        print(f"{label:22} {type(e).__name__}")
