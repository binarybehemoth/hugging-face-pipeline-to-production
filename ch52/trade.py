"""Chapter 52: the quality measure of the quantized models.

perplexity(model, tok, text=TEXT) -> (perplexity, bits_per_char)
"""
import math

import torch

from lantern import data

TEXT = "\n\n".join(d["text"] for d in data.handbook()[:6])


@torch.no_grad()
def perplexity(model, tok, text=TEXT, window=512, stride=256):
    """Perplexity and bits per character of text (the loop of 50.6)."""
    ids = tok(text, return_tensors="pt").input_ids.to(model.device)
    nll, count, done = 0.0, 0, 0
    for start in range(0, ids.shape[1], stride):
        end = min(start + window, ids.shape[1])
        x = ids[:, start:end]
        y = x.clone()
        y[:, :-(end - done)] = -100           # score each token once
        k = int((y[:, 1:] != -100).sum())
        nll += model(x, labels=y).loss.item() * k
        count, done = count + k, end
        if end == ids.shape[1]:
            break
    return math.exp(nll / count), nll / math.log(2) / len(text)
