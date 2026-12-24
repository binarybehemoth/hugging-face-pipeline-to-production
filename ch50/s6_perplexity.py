import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import data

text = "\n\n".join(d["text"] for d in data.handbook()[:6])
for repo in ["HuggingFaceTB/SmolLM2-135M-Instruct",
             "openai-community/gpt2"]:
    tok = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForCausalLM.from_pretrained(
        repo, dtype=torch.float32)
    ids = tok(text, return_tensors="pt").input_ids
    nll, count, done = 0.0, 0, 0
    for start in range(0, ids.shape[1], 256):       # stride 256
        end = min(start + 512, ids.shape[1])        # window 512
        x, y = ids[:, start:end], ids[:, start:end].clone()
        y[:, :-(end - done)] = -100                 # score once
        with torch.no_grad():
            loss = model(x, labels=y).loss          # mean, nats
        k = int((y[:, 1:] != -100).sum())
        nll, count, done = nll + loss.item() * k, count + k, end
        if end == ids.shape[1]:
            break
    print(f"{repo.split('/')[1][:12]:12} {count:,} tokens,"
          f" perplexity {math.exp(nll / count):.2f},"
          f" bits/char {nll / math.log(2) / len(text):.3f}")
