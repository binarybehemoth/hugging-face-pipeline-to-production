import gc

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import data, hw

print(f"cap: {hw.cap_gpu_memory():,.0f} MB")  # free now - 150 MB
repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             device_map="auto")
text = "\n\n".join(d["text"] for d in data.handbook()[:3])
ids = tok(text, return_tensors="pt")["input_ids"][:, :2000]
for rows in (6, 2):
    x = ids.repeat(rows, 1).to(model.device)
    try:
        with hw.peak() as p:
            model.generate(input_ids=x, max_new_tokens=4,
                           attention_mask=torch.ones_like(x))
        print(f"{rows} x 2,000 tokens: peak {p.gpu_mb:,.0f} MB")
    except torch.OutOfMemoryError as e:
        print(f"{rows} x 2,000 tokens: {type(e).__name__}"
              f" (RuntimeError: {isinstance(e, RuntimeError)})")
        print("  ", ". ".join(str(e).split(". ")[:2]) + ".")
    del x
    gc.collect()
    torch.cuda.empty_cache()
    print(f"   reserved after empty_cache:"
          f" {torch.cuda.memory_reserved() / 2**20:,.0f} MB")
