"""Other zero-shot routers on the first 100 test tickets (13.3.3).

Printed in the book as its output only: an NLI model with plain label
names, a smaller NLI model, two chat models asked for the label, and
the experimental decision pipeline.
"""
import torch
from transformers import pipeline

from ch13.baseline import PHRASES, ROUTER_MODEL, TEMPLATE
from lantern import data, hw, show

LABELS = list(data.LABELS)
test = data.tickets("test")[:100]
texts = [t["text"] for t in test]
gold = [t["label"] for t in test]
RULES = "\n".join(f"- {k}: {v}" for k, v in data.LABEL_RULES.items())
SYSTEM = ("You route customer messages of an outdoor-gear shop. Reply"
          " with exactly one label from this list and nothing else:\n"
          + RULES)
rows = []


def add(method, model, size, pred, seconds):
    acc = sum(p == g for p, g in zip(pred, gold)) / len(gold)
    rows.append({"method": method, "model": model, "size": size,
                 "acc": acc, "per s": hw.rate(len(gold), seconds)})


def nli(repo, cands, template, method, model, size):
    zs = pipeline("zero-shot-classification", model=repo)
    zs(texts[:2], candidate_labels=cands)                # warm up
    back = dict(zip(cands, LABELS))
    with hw.peak() as p:
        out = zs(texts, candidate_labels=cands, batch_size=16,
                 hypothesis_template=template)
    add(method, model, size, [back[o["labels"][0]] for o in out],
        p.seconds)


def label_of(reply):
    reply = reply.lower().replace(" ", "_")
    hits = [l for l in sorted(LABELS, key=len, reverse=True)
            if l in reply]
    return hits[0] if hits else "other"


def chat_prompt(repo, model, size):
    gen = pipeline("text-generation", model=repo)
    chats = [[{"role": "system", "content": SYSTEM},
              {"role": "user", "content": t}] for t in texts]
    kw = {"tokenizer_encode_kwargs": {"enable_thinking": False}}
    with hw.peak() as p:
        outs = gen(chats, max_new_tokens=8, do_sample=False,
                   return_full_text=False, batch_size=8, **kw)
    add("chat prompt", model, size,
        [label_of(o[0]["generated_text"]) for o in outs], p.seconds)
    return gen


nli(ROUTER_MODEL, LABELS, "This example is {}.",
    "label names", "ModernBERT NLI", "299 MB")
hw.free()
nli(ROUTER_MODEL, list(PHRASES.values()), TEMPLATE,
    "phrases (the router)", "ModernBERT NLI", "299 MB")
hw.free()
nli("MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
    list(PHRASES.values()), TEMPLATE, "phrases", "DeBERTa xsmall",
    "142 MB")
hw.free()
chat_prompt("HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM2-360M",
            "724 MB")
hw.free()
qwen = chat_prompt("Qwen/Qwen3-0.6B", "Qwen3-0.6B", "1.50 GB")
dec = pipeline("decision", model=qwen.model, tokenizer=qwen.tokenizer)
question = {"intent": {"type": "choice", "criteria": data.LABEL_RULES,
                       "instructions": "Which topic is this customer"
                                       " message about?"}}
with hw.peak() as p:
    pred = [dec({"state": t, "questions": question})["intent"]["choice"]
            for t in texts]
add("decision pipeline", "Qwen3-0.6B", "1.50 GB", pred, p.seconds)
del qwen, dec
torch.cuda.empty_cache() if torch.cuda.is_available() else None
show.table(rows, floats=2)
