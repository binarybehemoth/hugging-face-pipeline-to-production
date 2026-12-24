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
    logits = model(**enc).logits[0, -1]     # the next token only
top = logits.topk(3)
print(tuple(logits.shape), [tok.decode(i) for i in top.indices],
      [round(v, 2) for v in top.values.tolist()])
for T in (0.5, 1.0, 1.5):
    p = torch.softmax(logits / T, dim=-1)
    cum = p.sort(descending=True).values.cumsum(0)
    best = " ".join(f"{v:.3f}" for v in p.topk(3).values)
    keep_p = int((cum < 0.9).sum()) + 1
    keep_min = int((p >= 0.1 * p.max()).sum())
    print(f"T={T}  p {best}  top_p=0.9: {keep_p:4}",
          f" min_p=0.1: {keep_min}")
