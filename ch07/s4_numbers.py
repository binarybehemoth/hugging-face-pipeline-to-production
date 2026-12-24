from huggingface_hub import HfApi

from lantern import show

R = "HuggingFaceTB/SmolLM2-135M-Instruct"
info = HfApi(token=False).model_info(R, expand=[
    "safetensors", "usedStorage", "downloads",
    "downloadsAllTime", "baseModels",
    "childrenModelCount"])
print("parameters by type:", info.safetensors.parameters)
print("whole history stored:", show.size(info.used_storage))
print("downloads, last 30 days:", show.num(info.downloads))
print("downloads, all time:", show.num(info.downloads_all_time))
base = info.base_models
print("base model:", base["models"][0]["id"],
      "| relation:", base["relation"])
kids = info.children_model_count.items()
print("children:", ", ".join(f"{k} {n}" for k, n in kids if n))
