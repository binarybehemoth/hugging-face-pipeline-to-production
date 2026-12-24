"""Exercise 1 of Chapter 17: s1_logits.py with T = 3.0 added."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)
msgs = [{"role": "user",
         "content": "Name one thing every camper should pack."}]
enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt")
with torch.no_grad():
    logits = model(**enc).logits[0, -1]
for T in (0.5, 1.0, 1.5, 3.0):
    p = torch.softmax(logits / T, dim=-1)
    cum = p.sort(descending=True).values.cumsum(0)
    best = " ".join(f"{v:.4f}" for v in p.topk(3).values)
    keep_p = int((cum < 0.9).sum()) + 1
    keep_min = int((p >= 0.1 * p.max()).sum())
    print(f"T={T}  p {best}  top_p=0.9: {keep_p:6}",
          f" min_p=0.1: {keep_min}")
print("vocabulary:", logits.shape[0])
