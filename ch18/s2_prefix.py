import copy
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import DynamicCache

from ch18.measure import Clock
from lantern import data

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             device_map="auto")
hi = tok("Hi", return_tensors="pt").to(model.device)
model.generate(**hi, max_new_tokens=2)                  # warm-up

policy = data.handbook()[0]["text"][:3000]
head = [{"role": "system",
         "content": "Answer from this policy only.\n\n" + policy}]
prefix = tok.apply_chat_template(head, return_tensors="pt")
with torch.no_grad():
    cached = model(**prefix.to(model.device),
                   cache=DynamicCache()).cache
ids0 = prefix["input_ids"][0].cpu()
for q in ["How long do I have to return an item?",
          "Can I return a used tent?"]:
    msgs = head + [{"role": "user", "content": q}]
    enc = tok.apply_chat_template(msgs, return_tensors="pt",
                                  add_generation_prompt=True)
    assert torch.equal(enc["input_ids"][0, :len(ids0)], ids0)
    ms = []
    for cache in (None, copy.deepcopy(cached)):
        clock, t0 = Clock(), time.perf_counter()
        model.generate(**enc.to(model.device), cache=cache,
                       max_new_tokens=20, do_sample=False,
                       stopping_criteria=[clock])
        ms.append((clock.times[0] - t0) * 1000)
    print(f"{q:38} first token {ms[0]:.0f} -> {ms[1]:.0f} ms")
