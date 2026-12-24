"""Exercise 4: three-shot ARC-Easy for the 360M, with intervals."""
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from ch50.metrics import bootstrap_ci

arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
arc = arc.shuffle(seed=0).select(range(50))
train = load_dataset("allenai/ai2_arc", "ARC-Easy", split="train")
shots = ""
for ex in train.select(range(3)):
    answer = ex["choices"]["text"][
        ex["choices"]["label"].index(ex["answerKey"])]
    shots += f"Question: {ex['question']}\nAnswer: {answer}\n\n"


@torch.no_grad()
def choice_sums(model, tok, prompt, choices):
    p = tok(prompt)["input_ids"]
    seqs = [p + tok(" " + c)["input_ids"] for c in choices]
    ids = torch.full((len(seqs), max(map(len, seqs))),
                     tok.pad_token_id)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
    logp = model(ids.to(model.device)).logits.float().log_softmax(-1)
    return [logp[i, len(p) - 1:len(s) - 1].gather(
        1, torch.tensor(s[len(p):], device=model.device)[:, None]
    ).sum().item() for i, s in enumerate(seqs)]


model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
hits = {"zero-shot": [], "three-shot": []}
for ex in arc:
    gold = ex["choices"]["label"].index(ex["answerKey"])
    q = f"Question: {ex['question']}\nAnswer:"
    for name, prompt in (("zero-shot", q), ("three-shot", shots + q)):
        s = choice_sums(model, tok, prompt, ex["choices"]["text"])
        hits[name].append(max(range(len(s)), key=s.__getitem__) == gold)
for name, h in hits.items():
    ci = bootstrap_ci([True] * len(h), h)
    print(f"{name:10}: {ci['value']:.2f} (95% CI {ci['low']:.2f}-{ci['high']:.2f})")
d = bootstrap_ci([True] * 50, hits["three-shot"],
                 y_pred_b=hits["zero-shot"])
print(f"paired gain {d['diff']:+.2f} (95% CI {d['low']:+.2f} to {d['high']:+.2f})")
