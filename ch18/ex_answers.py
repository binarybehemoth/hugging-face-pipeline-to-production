"""Answers to the exercises of Chapter 18 (exercises 2, 3 and 4).
Run with the GPU: python ex_answers.py in this folder
(about 2 minutes on a GTX 1650)."""
import json

from transformers import AutoModelForCausalLM, AutoTokenizer

from ch18.measure import measure
from lantern import data, hw, shop, show

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(repo, device_map="auto")

# Exercise 2: prompt lookup on a task that copies an order's items.
order = shop.get_order("LL-48213")
items = "\n".join(f"- {i['qty']} x {i['name']}, USD {i['price']:.2f}"
                  for i in order["items"])
prompt = ("Write a two-line reply that lists these items exactly as "
          "given:\n" + items)
msgs = [{"role": "user", "content": prompt}]
enc = tok.apply_chat_template(msgs, return_tensors="pt",
                              add_generation_prompt=True).to(model.device)
model.generate(**enc, max_new_tokens=4)                 # warm-up
print("== exercise 2")
ref = None
for k in (None, 3, 5):
    kw = {} if k is None else {"prompt_lookup_num_tokens": k}
    with hw.peak() as p:
        out = model.generate(**enc, max_new_tokens=60, do_sample=False,
                             **kw)
    new = out[0, enc["input_ids"].shape[1]:]
    ref = ref if ref is not None else new.tolist()
    print(f"lookup={k}: {len(new) / p.seconds:5.1f} tok/s, "
          f"same as plain: {new.tolist() == ref}")
show.say(show.safe(tok.decode(new, skip_special_tokens=True)))

# Exercise 3: measure the 135M and 360M models at batch 1.
print("== exercise 3")
ask = [{"role": "user",
        "content": "Explain how to choose a sleeping bag for winter."}]
rows = []
small_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
small = AutoModelForCausalLM.from_pretrained(small_id, device_map="auto")
small_tok = AutoTokenizer.from_pretrained(small_id)
for name, m, t in (("135M", small, small_tok), ("360M", model, tok)):
    r = measure(m, t, ask, max_new_tokens=48)
    r["params_M"] = round(sum(x.numel() for x in m.parameters()) / 1e6)
    rows.append({"model": name, **r})
show.table(rows)
del small

# Exercise 4: larger batches of the 16 tickets, repeated.
print("== exercise 4")
ask4 = "Reply to this customer in one sentence: "
chats = [[{"role": "user", "content": ask4 + t["text"]}]
         for t in data.tickets("test")[:16]]
for size in (16, 32, 64):
    batch = (chats * 4)[:size]
    enc = tok.apply_chat_template(batch, add_generation_prompt=True,
                                  padding=True, return_tensors="pt")
    with hw.peak() as p:
        out = model.generate(**enc.to(model.device), max_new_tokens=40,
                             do_sample=False)
    print(f"batch {size:2}: {p.seconds:4.1f} s, "
          f"{size / p.seconds:5.1f} replies/s, peak {p.gpu_mb:.0f} MB")
