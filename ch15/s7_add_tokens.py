import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(
    repo, dtype=torch.float32)              # float32 on a CPU
text = "Ship LL-48213 with Pinecrest Parcel"
lantern.show.tokens(tok, text)
added = tok.add_tokens(["Pinecrest", "LL-"])
print("added", added, "| len(tok)", len(tok), "| vocab_size",
      tok.vocab_size)
lantern.show.tokens(tok, text)
ids = tok(text, return_tensors="pt")["input_ids"]
try:
    model(ids)
except IndexError as e:
    print("IndexError:", e)

emb = model.resize_token_embeddings(len(tok))
print("embeddings", tuple(emb.weight.shape),
      "| config.vocab_size", model.config.vocab_size)
mean = emb.weight[:-2].mean(dim=0)
cos = torch.cosine_similarity(emb.weight[-2:], mean, dim=-1)
print("new rows vs mean of old rows:",
      [round(c, 3) for c in cos.tolist()])
