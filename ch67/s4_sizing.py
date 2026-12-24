import torch
from transformers import AutoConfig, AutoModelForCausalLM

from lantern import show

rows = []
for repo in ("HuggingFaceTB/SmolLM2-360M-Instruct",
             "Qwen/Qwen3-0.6B",
             "HuggingFaceTB/SmolLM2-1.7B-Instruct"):
    c = AutoConfig.from_pretrained(repo)       # config.json only
    with torch.device("meta"):                 # shapes, no memory
        n = sum(p.numel() for p in
                AutoModelForCausalLM.from_config(c).parameters())
    d = getattr(c, "head_dim", None) or (
        c.hidden_size // c.num_attention_heads)
    kv = 2 * c.num_hidden_layers * c.num_key_value_heads * d * 2
    rows.append({"model": repo.split("/")[1][:12],
                 "params": show.num(n), "16-bit": n * 2e-9,
                 "4-bit": n * 0.5e-9, "KiB/tok": kv / 1024,
                 "4,096": kv * 4096e-9,
                 "4 x 4,096": kv * 16384e-9})
show.table(rows, floats=2)
