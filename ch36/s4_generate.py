import json
import random

import transformers
from transformers import pipeline, set_seed

import lantern
from lantern import data, show

transformers.logging.set_verbosity_error()
gen = pipeline("text-generation",
               model="HuggingFaceTB/SmolLM2-360M-Instruct")
real = [r for r in data.tickets("train") if not r["noisy"]]
products = [p["name"] for p in data.products()]
rnd = random.Random(0)
jobs = []
for label, rule in data.LABEL_RULES.items():
    shots = [r["text"] for r in real if r["label"] == label][:6]
    for shot in shots:
        ask = ("Write one short message from a customer of an "
               f"outdoor gear shop. Topic: {rule}."
               f' Mention "{rnd.choice(products)}" if it fits. '
               f'Example: "{shot}" Write a different message. '
               "Reply with the message only.")
        msgs = [{"role": "user", "content": ask}]
        jobs.append((label, shot, msgs))
set_seed(0)
outs = gen([m for *_, m in jobs], max_new_tokens=70,
           do_sample=True, temperature=0.9, top_p=0.95,
           batch_size=8)
path = lantern.work("ch36/generated.jsonl")
with open(path, "w", encoding="utf-8") as f:
    for (label, shot, _), out in zip(jobs, outs):
        text = out[0]["generated_text"][-1]["content"].strip()
        f.write(json.dumps({"label": label, "shot": shot,
                            "text": text}) + "\n")
rows = [json.loads(line) for line in open(path, encoding="utf-8")]
print(len(rows), "tickets in", path.name)
for r in rows[::16]:
    flat = show.safe(" ".join(r["text"].split()))
    show.say(f"[{r['label']}] {show.cut(flat, 110)}")
