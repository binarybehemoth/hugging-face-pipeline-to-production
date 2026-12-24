import json

from huggingface_hub import HfApi, HfFileSystem

R = "HuggingFaceTB/SmolLM2-135M-Instruct"
REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
api = HfApi(token=False)
plain = api.model_info(R, revision=REV)
full = api.model_info(R, revision=REV, files_metadata=True)
print("size:", plain.siblings[0].size, "then",
      f"{sum(s.size for s in full.siblings):,} bytes in all")
fs = HfFileSystem(token=False)
config = json.loads(fs.read_text(f"{R}@{REV}/config.json"))
print(config["architectures"], config["num_hidden_layers"],
      "layers of width", config["hidden_size"])
only = api.model_info(R, expand=["safetensors"])
print(only.safetensors.parameters, "| sha:", only.sha)
