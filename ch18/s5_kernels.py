import os
import time

from transformers import AutoModelForCausalLM

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
print("USE_HUB_KERNELS =", os.environ["USE_HUB_KERNELS"])
for kw in ({}, {"use_kernels": False}):
    t0 = time.perf_counter()
    try:
        model = AutoModelForCausalLM.from_pretrained(
            repo, device_map="auto", **kw)
        result = str(model.device)
    except Exception as e:
        result = f"{type(e).__name__}: {str(e)[:28]}"
    print(f"{kw} -> {result} ({time.perf_counter() - t0:.1f} s)")
layers = {getattr(type(m), "kernel_layer_name", None)
          for m in model.modules()} - {None}
print("layers with a Hub kernel:", sorted(layers))
