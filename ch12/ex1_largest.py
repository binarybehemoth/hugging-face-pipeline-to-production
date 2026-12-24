import json
import os
import struct

from huggingface_hub import hf_hub_download

path = hf_hub_download("HuggingFaceTB/SmolLM2-135M-Instruct",
                       "model.safetensors")       # from the cache
with open(path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
header.pop("__metadata__")
size = os.path.getsize(path)
spans = {name: t["data_offsets"][1] - t["data_offsets"][0]
         for name, t in header.items()}
for name in sorted(spans, key=spans.get, reverse=True)[:5]:
    print(f"{name:38} {spans[name]:>11,} {spans[name] / size:6.1%}")
