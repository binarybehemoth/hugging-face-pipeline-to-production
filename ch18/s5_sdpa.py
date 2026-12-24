from contextlib import nullcontext

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM

from lantern import hw

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
ids = torch.randint(100, 40000, (1, 2048))         # 2,048 tokens
kernels = [("default", None), ("math", SDPBackend.MATH),
           ("efficient", SDPBackend.EFFICIENT_ATTENTION)]
for dtype in (torch.bfloat16, torch.float32):
    model = AutoModelForCausalLM.from_pretrained(
        repo, dtype=dtype, device_map="auto")
    x = ids.to(model.device)
    base = torch.cuda.memory_allocated() / 2**20    # the weights
    for name, kernel in kernels:
        force = sdpa_kernel(kernel) if kernel else nullcontext()
        try:
            with torch.no_grad(), force, hw.peak() as p:
                model(input_ids=x, logits_to_keep=1)
            result = f"peak +{p.gpu_mb - base:.0f} MB"
        except RuntimeError as e:
            result = f"RuntimeError: {str(e).split('.')[0]}"
        print(f"{str(dtype)[6:]:8} {name:9} {result}")
