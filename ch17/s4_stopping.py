import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import show

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)
msgs = [{"role": "user", "content": "List three things to "
         "pack for a winter camping trip, one per line."}]
enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt")
n = enc["input_ids"].shape[1]
newline = tok.encode("\n", add_special_tokens=False)[0]
for kw in ({}, {"stop_strings": ["2."], "tokenizer": tok},
           {"stop_strings": ["2."]},
           {"eos_token_id": [tok.eos_token_id, newline]}):
    try:
        out = model.generate(**enc, max_new_tokens=80,
                             do_sample=False, **kw)
    except ValueError as e:
        print(list(kw), "ValueError:", show.cut(e, 36))
        continue
    reply = tok.decode(out[0, n:], skip_special_tokens=True)
    print(list(kw), out.shape[1] - n, "tokens:")
    show.say(repr(show.safe(reply)), indent="  ")
