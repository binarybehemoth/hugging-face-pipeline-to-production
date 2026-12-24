"""Answer to exercise 2 of Chapter 67: s4_sizing.py with 16 slots of
8,192 tokens, against the 2.6 to 3.3 GB free on the book's 4 GB card;
and how many 8,192-token slots fit in 3.0 GB."""
import torch
from transformers import AutoConfig, AutoModelForCausalLM

SLOTS, CTX, FREE = 16, 8192, (2.6, 3.3)
for repo in ("HuggingFaceTB/SmolLM2-360M-Instruct",
             "Qwen/Qwen3-0.6B",
             "HuggingFaceTB/SmolLM2-1.7B-Instruct"):
    c = AutoConfig.from_pretrained(repo)
    with torch.device("meta"):
        n = sum(p.numel() for p in
                AutoModelForCausalLM.from_config(c).parameters())
    d = getattr(c, "head_dim", None) or (
        c.hidden_size // c.num_attention_heads)
    kv = 2 * c.num_hidden_layers * c.num_key_value_heads * d * 2
    cache = kv * SLOTS * CTX / 1e9
    for bits, w in (("16-bit", n * 2e-9), ("4-bit", n * 0.5e-9)):
        total = w + cache
        fits = "fits" if total <= FREE[0] else (
            "fits only at 3.3 GB" if total <= FREE[1] else "no")
        slots = int((3.0 - w) / (kv * CTX / 1e9))
        print(f"{repo.split('/')[1][:12]:12} {bits:6} weights {w:.2f}"
              f" + cache {cache:.2f} = {total:.2f} GB: {fits};"
              f" 8,192-token slots in 3.0 GB: {max(slots, 0)}")
