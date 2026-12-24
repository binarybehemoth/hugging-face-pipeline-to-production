from huggingface_hub import HfApi

from lantern import show

api, GiB, rows = HfApi(), 2**30, []
for repo in ("HuggingFaceTB/SmolLM2-1.7B-Instruct",
             "Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B"):
    meta = api.get_safetensors_metadata(repo)   # headers only
    n = sum(meta.parameter_count.values())
    rows.append({"model": repo.split("/")[1],
                 "parameters": f"{n:,}",
                 "type": ",".join(meta.parameter_count),
                 "files": len(meta.files_metadata),
                 "16-bit": n * 2 / GiB, "4-bit": n / 2 / GiB})
show.table(rows, floats=2)
