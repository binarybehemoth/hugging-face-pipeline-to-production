import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)
ids = tok("Larch & Lantern ships to",
          return_tensors="pt").input_ids
with torch.no_grad():
    out = model(input_ids=ids, labels=ids)
print("logits", tuple(out.logits.shape), f"loss {out.loss:.3f}",
      "| cache", type(out.cache).__name__)

by_hand = F.cross_entropy(out.logits[0, :-1], ids[0, 1:])
print(f"by hand: {by_hand:.3f}")
