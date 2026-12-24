from collections import Counter

from accelerate import infer_auto_device_map, init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
config = AutoConfig.from_pretrained(repo)
with init_empty_weights():              # shapes only, no memory
    model = AutoModelForCausalLM.from_config(config)
print("untied:", f"{model.num_parameters():,}", model.device)
model.tie_weights()                     # one embedding matrix
print("tied:  ", f"{model.num_parameters():,}")
for gpu in ("200MiB", "400MiB", "3GiB"):
    dmap = infer_auto_device_map(
        model, max_memory={0: gpu, "cpu": "8GiB"},
        no_split_module_classes=model._no_split_modules)
    print(f"GPU {gpu:6}", dict(Counter(dmap.values())),
          list(dmap)[:2])
