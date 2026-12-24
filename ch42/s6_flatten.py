import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          DataCollatorWithFlattening)

from lantern import data

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)
a, b = (tok(p["text"])["input_ids"][:60]
        for p in data.passages()[:2])
flat = DataCollatorWithFlattening()([{"input_ids": a},
                                     {"input_ids": b}])
print(list(flat), flat["position_ids"][0, 58:62].tolist())

def nll_b(ids, **kw):              # mean loss on b's tokens
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids]), **kw).logits
    logp = logits[0, -len(b):-1].log_softmax(-1)
    return -logp.gather(-1, torch.tensor(b[1:])[:, None]).mean()

both = flat["position_ids"]
print(f"b alone                   {nll_b(b):.4f}")
print(f"flattened, use_cache=False"
      f" {nll_b(a + b, position_ids=both, use_cache=False):.4f}")
print(f"flattened, use_cache=True "
      f" {nll_b(a + b, position_ids=both, use_cache=True):.4f}")
