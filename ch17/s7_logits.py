import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          LogitsProcessor)

from lantern import show

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)

class Ban(LogitsProcessor):
    def __init__(self, ids):
        self.ids = torch.tensor(ids)
    def __call__(self, input_ids, scores):  # (batch, vocab)
        scores[:, self.ids] = -float("inf")
        return scores

vocab = tok.get_vocab()                 # token -> id
mark = chr(0x120)                       # the BPE space mark
banned = [i for t, i in vocab.items()
          if t.lstrip(mark).lower() in ("down", "synthetic")]
cases = {
    "plain": {},
    "sequence_bias": {"sequence_bias": {(vocab["Down"],): -10.}},
    "Ban": {"logits_processor": [Ban(banned)]}}
msgs = [{"role": "user", "content": "Which is warmer, down or "
         "synthetic insulation? Answer in one sentence."}]
enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt")
for label, kw in cases.items():
    out = model.generate(**enc, do_sample=False,
                         **{"max_new_tokens": 24, **kw})
    reply = tok.decode(out[0, enc["input_ids"].shape[1]:],
                       skip_special_tokens=True)
    show.say(f"{label}: {show.safe(reply)}")
