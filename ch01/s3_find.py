import json

from huggingface_hub import HfApi, hf_hub_download

api = HfApi()
models = api.list_models(author="HuggingFaceTB",
                         search="SmolLM2-135M",
                         sort="downloads", limit=4)
for m in models:
    print(m.id)
path = hf_hub_download("HuggingFaceTB/SmolLM2-135M-Instruct",
                       "config.json")
with open(path) as f:
    config = json.load(f)
print(config["model_type"], config["num_hidden_layers"],
      "layers,", config["hidden_size"], "wide")
