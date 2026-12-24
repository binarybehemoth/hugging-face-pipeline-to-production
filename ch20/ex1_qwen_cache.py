"""Answer to exercise 1 of Chapter 20: the cache formula of 20.1 for
Qwen3-0.6B, checked against one forward pass (CPU, about 20 s)."""
import torch
from transformers import AutoModelForCausalLM

repo = "Qwen/Qwen3-0.6B"
model = AutoModelForCausalLM.from_pretrained(repo)   # bfloat16
c = model.config
per_token = (2 * c.num_hidden_layers * c.num_key_value_heads
             * c.head_dim * model.dtype.itemsize)
print(f"{c.num_hidden_layers} layers, {c.num_key_value_heads} kv heads"
      f" of {c.head_dim}, {model.dtype}: {per_token:,} bytes/token")
ids = torch.randint(100, 40000, (1, 256))
with torch.no_grad():
    out = model(input_ids=ids, logits_to_keep=1)
cache = sum(layer.keys.nbytes + layer.values.nbytes
            for layer in out.cache.layers)
print(f"256 tokens: measured {cache:,} bytes,"
      f" formula {256 * per_token:,} bytes")
