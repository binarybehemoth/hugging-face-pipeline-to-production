from huggingface_hub import HfApi

from lantern import show

api = HfApi(token=False)
print("-- encoders for the router: task, library, license")
found = api.list_models(
    pipeline_tag="text-classification",
    filter=["transformers", "license:apache-2.0", "en"],
    sort="downloads", limit=3)
for m in found:
    print(f"{m.downloads / 1e6:4.1f}M {m.id}")

print("-- by size: two ways to write the same range")
for size in ["min:100M,max:500M", "min:0.1B,max:0.5B"]:
    found = api.list_models(author="HuggingFaceTB",
                            num_parameters=size, gated=False,
                            expand=["safetensors"], limit=100)
    n = [sum(m.safetensors.parameters.values())
         for m in found if m.safetensors]
    lo, hi = min(n, default=0), max(n, default=0)
    print(f"{size:18} {len(n):3} models,",
          show.num(lo), "to", show.num(hi))
