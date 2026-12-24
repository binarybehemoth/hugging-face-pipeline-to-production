"""Answer to exercise 4 of Chapter 20: the longest prompt that
SmolLM2-1.7B-Instruct in 4 bits can prefill under a memory cap
(GPU, about 1 minute)."""
import gc

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)

from lantern import data, hw

print(f"cap: {hw.cap_gpu_memory():,.0f} MB")
repo = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
bnb = BitsAndBytesConfig(load_in_4bit=True,
                         bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(
    repo, device_map="auto", quantization_config=bnb)
weights = torch.cuda.memory_allocated() / 2**20
text = "\n\n".join(d["text"] for d in data.handbook())
ids = tok(text, add_special_tokens=False,
          return_tensors="pt")["input_ids"]
for length in (2048, 2560, 3072, 3584, 4096, 6144, 8192):
    x = ids[:, :length].to(model.device)
    try:
        with torch.no_grad(), hw.peak() as p:
            out = model(input_ids=x, logits_to_keep=1)
        cache = sum(layer.keys.nbytes + layer.values.nbytes
                    for layer in out.cache.layers) / 2**20
        print(f"{length:5} tokens: peak {p.gpu_mb:5,.0f} MB,"
              f" cache {cache:4.0f} MB, {p.seconds:.1f} s")
        del out
    except torch.OutOfMemoryError as e:
        print(f"{length:5} tokens:", str(e).split(". ")[1])
        break
    finally:
        del x
        gc.collect()
        torch.cuda.empty_cache()
print(f"weights {weights:,.0f} MB")
