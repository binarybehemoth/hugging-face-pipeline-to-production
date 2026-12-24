import json
import struct

from huggingface_hub import hf_hub_download

path = hf_hub_download("HuggingFaceTB/SmolLM2-135M-Instruct",
                       "model.safetensors")       # from the cache
with open(path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]       # 8-byte length
    header = json.loads(f.read(n))              # n bytes of JSON
print("__metadata__:", header.pop("__metadata__"))
name, info = min(header.items(),
                 key=lambda kv: kv[1]["data_offsets"][0])
print("first of", len(header), "tensors:", name)
print(" ", info["dtype"], info["shape"], info["data_offsets"])
end = max(t["data_offsets"][1] for t in header.values())
print(f"8 + {n:,} + {end:,} = {8 + n + end:,} bytes")
