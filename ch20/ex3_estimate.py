"""Answer to exercise 3 of Chapter 20: s3_estimate.py on two other
models (online, metadata only, a few seconds)."""
from huggingface_hub import HfApi

from lantern import show

api, GiB, rows = HfApi(), 2**30, []
for repo in ("Qwen/Qwen3-1.7B", "HuggingFaceTB/SmolLM3-3B"):
    meta = api.get_safetensors_metadata(repo)   # headers only
    n = sum(meta.parameter_count.values())
    rows.append({"model": repo.split("/")[1],
                 "parameters": f"{n:,}",
                 "type": ",".join(meta.parameter_count),
                 "files": len(meta.files_metadata),
                 "16-bit": n * 2 / GiB, "4-bit": n / 2 / GiB})
show.table(rows, floats=2)
