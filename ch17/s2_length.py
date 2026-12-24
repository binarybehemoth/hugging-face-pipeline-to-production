import warnings

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import show

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)
enc = tok("The best way to pitch a tent is", return_tensors="pt")
n = enc["input_ids"].shape[1]
for kw in ({}, {"max_length": 12}, {"max_new_tokens": 12},
           {"max_length": 6}, {"max_new_token": 12}):
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = model.generate(**enc, do_sample=False, **kw)
        print(f"{kw}: prompt {n} + {out.shape[1] - n} new tokens")
        for w in caught:
            print("   warning:", show.cut(w.message, 54))
    except ValueError as e:
        print(f"{kw}: ValueError")
        first = str(e).split(". ")[0]
        show.say(show.cut(first, 118), indent="   ")
