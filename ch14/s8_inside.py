from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import show

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)
total = model.num_parameters()
body = model.num_parameters(exclude_embeddings=True)
mb = model.get_memory_footprint() / 2**20
print(f"{total:,} parameters, {body:,} outside the",
      f"embeddings, {mb:.0f} MB")
print(len(list(model.named_modules())), "modules; tied head:",
      model.lm_head.weight is model.model.embed_tokens.weight)
kinds = Counter()
for name, p in model.named_parameters():
    kind = name.split(".")[-2]
    kinds["norms" if "norm" in kind else kind] += p.numel()
show.table([(k, f"{n:,}", f"{n / total:.1%}")
            for k, n in kinds.most_common()],
           headers=["kind", "parameters", "share"], align="lrr")

tok = AutoTokenizer.from_pretrained(repo)
batch = tok("Larch & Lantern ships to", return_tensors="pt")
seen = []
handle = model.model.layers[10].mlp.register_forward_hook(
    lambda module, args, output: seen.append(output))
with torch.no_grad():
    out = model(**batch, output_hidden_states=True)
handle.remove()
print("hook:", tuple(seen[0].shape), "| hidden states:",
      len(out.hidden_states), tuple(out.hidden_states[11].shape))
