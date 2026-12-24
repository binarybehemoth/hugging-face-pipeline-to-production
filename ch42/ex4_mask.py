"""Answer 4 (CPU): a hand-built 4-D block-diagonal causal mask with use_cache=True."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorWithFlattening
from lantern import data

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float32)
a, b = (tok(p["text"])["input_ids"][:60] for p in data.passages()[:2])
flat = DataCollatorWithFlattening()([{"input_ids": a}, {"input_ids": b}])
n = len(a) + len(b)
seq = torch.tensor([0] * len(a) + [1] * len(b))
causal = torch.ones(n, n, dtype=torch.bool).tril()
mask = (causal & (seq[:, None] == seq[None, :]))[None, None]
print("mask", tuple(mask.shape), "rows of b see a:", bool(mask[0, 0, len(a):, :len(a)].any()))

def nll_b(ids, **kw):
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids]), **kw).logits
    logp = logits[0, -len(b):-1].log_softmax(-1)
    return -logp.gather(-1, torch.tensor(b[1:])[:, None]).mean()

print(f"b alone                         {nll_b(b):.4f}")
print(f"4-D mask, positions, cache on   {nll_b(a + b, attention_mask=mask, position_ids=flat['position_ids'], use_cache=True):.4f}")
print(f"4-D mask, no positions          {nll_b(a + b, attention_mask=mask, use_cache=True):.4f}")
