import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import data, hw, show

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)
policy = data.handbook()[0]["text"]
rows = []
for chars in (0, 1200, 4000):
    question = "How long do I have to return a tent?"
    if chars:
        question = policy[:chars] + "\n\n" + question
    enc = tok.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True, return_tensors="pt")
    row = {"prompt tokens": enc["input_ids"].shape[1]}
    for use_cache in (True, False):
        with hw.Timer() as t:
            model.generate(**enc, max_new_tokens=20, min_new_tokens=20,
                           do_sample=False, use_cache=use_cache)
        key = "with cache" if use_cache else "without"
        row[key] = f"{hw.rate(20, t.seconds):.1f} tok/s"
    rows.append(row)
print("SmolLM2-135M-Instruct, float32, CPU, 20 new tokens, greedy")
show.table(rows)
