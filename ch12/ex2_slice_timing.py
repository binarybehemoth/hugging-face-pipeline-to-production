import time

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file

path = hf_hub_download("HuggingFaceTB/SmolLM2-135M-Instruct",
                       "model.safetensors")       # from the cache
start = time.perf_counter()
with safe_open(path, framework="pt") as f:
    row = f.get_slice("model.embed_tokens.weight")[1000:1001]
print("one row:", tuple(row.shape), row.dtype,
      f"{(time.perf_counter() - start) * 1000:.1f} ms")
for backend in ("mmap", "pread"):
    start = time.perf_counter()
    everything = load_file(path, backend=backend)
    total = sum(t.float().sum().item() for t in everything.values())
    print(f"load_file ({backend}) and touch every value:",
          f"{time.perf_counter() - start:.2f} s")
print("same row:", bool((everything["model.embed_tokens.weight"]
                         [1000:1001] == row).all()))
