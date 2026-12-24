import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import show

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)
msgs = [{"role": "user", "content": "Which is warmer, down or "
         "synthetic insulation? Answer in one sentence."}]
enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt")
out = model.generate(**enc, max_new_tokens=12, do_sample=False,
                     return_dict_in_generate=True,
                     output_scores=True, output_logits=True)
print(type(out).__name__, *out.keys())
same = torch.equal(out.scores[0], out.logits[0])
print(len(out.scores), "steps x", tuple(out.scores[0].shape),
      "| scores == logits:", same)
logp = model.compute_transition_scores(out.sequences, out.scores,
                                       normalize_logits=True)[0]
new = out.sequences[0, enc["input_ids"].shape[1]:]
rows = [{"token": repr(tok.decode(t)), "log p": s.item(),
         "p": math.exp(s.item())} for t, s in zip(new, logp)]
show.table(rows[:4])

def perplexity(model, tok, text):
    ids = tok(text, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        loss = model(input_ids=ids, labels=ids).loss
    return f"{math.exp(loss):,.1f} ({ids.shape[1]} tok)"

gpt2 = "openai-community/gpt2"
g_tok = AutoTokenizer.from_pretrained(gpt2)
g_model = AutoModelForCausalLM.from_pretrained(
    gpt2, dtype=torch.float32)
rows = []
for text in ("Our tents ship within two business days.",
             "Days business two within ship tents our.",
             "Unused items can be returned within 30 days of "
             "delivery for a full refund."):
    rows.append({"text": text,
                 "SmolLM2-135M": perplexity(model, tok, text),
                 "gpt2": perplexity(g_model, g_tok, text)})
show.table(rows)
