import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
names = sorted({p["name"] for p in lantern.data.products()})
cost = sorted(names,
              key=lambda n: -len(tok(" " + n)["input_ids"]))
top = cost[:3]
for name in top:
    print(f"{name:32} {len(tok(' ' + name)['input_ids'])} tokens")
model = AutoModelForCausalLM.from_pretrained(
    repo, dtype=torch.float32)
print("added:", tok.add_tokens(top))
emb = model.resize_token_embeddings(len(tok))
mean = emb.weight[:-3].mean(dim=0)
cos = torch.cosine_similarity(emb.weight[-3:], mean, dim=-1)
print("rows", tuple(emb.weight.shape), "cosine to mean:",
      [round(c, 3) for c in cos.tolist()])
