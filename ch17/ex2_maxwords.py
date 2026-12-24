"""Exercise 2 of Chapter 17: a StoppingCriteria that stops a row once
its reply holds eight words, on the list question of s4_stopping.py,
alone and in a left-padded batch of two."""
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          StoppingCriteria)

from lantern import show

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)

class MaxWords(StoppingCriteria):       # one bool per row
    def __init__(self, start, words):
        self.start, self.words = start, words
    def __call__(self, input_ids, scores, **kwargs):
        texts = tok.decode(input_ids[:, self.start:],
                           skip_special_tokens=True)
        return torch.tensor([len(t.split()) >= self.words
                             for t in texts])

questions = ["List three things to pack for a winter camping trip,"
             " one per line.", "Name one knot for guy lines."]
for batch in ([questions[0]], questions):
    chats = [[{"role": "user", "content": q}] for q in batch]
    enc = tok.apply_chat_template(chats, add_generation_prompt=True,
                                  padding=True, return_tensors="pt")
    n = enc["input_ids"].shape[1]
    out = model.generate(**enc, max_new_tokens=80, do_sample=False,
                         stopping_criteria=[MaxWords(n, 8)])
    for row in tok.decode(out[:, n:], skip_special_tokens=True):
        print(len(row.split()), "words:", repr(show.safe(row)))
