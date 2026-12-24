import json

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern
from lantern import hw, show

arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
arc = arc.shuffle(seed=0).select(range(100))     # a fixed sample


@torch.no_grad()
def choice_logprobs(model, tok, prompt, choices):
    """Sum and mean log-probability of each choice's tokens."""
    p = tok(prompt)["input_ids"]
    seqs = [p + tok(" " + c)["input_ids"] for c in choices]
    ids = torch.full((len(seqs), max(map(len, seqs))),
                     tok.pad_token_id)          # right padding
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
    logits = model(ids.to(model.device)).logits
    logp = logits.float().log_softmax(-1)
    scores = []
    for i, s in enumerate(seqs):
        target = torch.tensor(s[len(p):], device=model.device)
        # the logits at position t predict the token at t + 1
        lp = logp[i, len(p) - 1:len(s) - 1].gather(
            1, target[:, None])
        scores.append([lp.sum().item(), lp.mean().item()])
    return torch.tensor(scores)        # one row per choice


@torch.no_grad()
def letter_choice(model, tok, ex, **template_kw):
    """The option letter whose token gets the highest logit."""
    labels, texts = ex["choices"]["label"], ex["choices"]["text"]
    options = "\n".join(f"{a}. {t}"
                        for a, t in zip(labels, texts))
    ask = (f"{ex['question']}\n{options}\n"
           "Answer with the letter only.")
    enc = tok.apply_chat_template(
        [{"role": "user", "content": ask}],
        add_generation_prompt=True, return_tensors="pt",
        **template_kw).to(model.device)
    last = model(**enc).logits[0, -1]
    ids = [tok(a)["input_ids"][0] for a in labels]
    return labels[int(last[ids].argmax())]


rows, saved = [], {}
for model_id in ["HuggingFaceTB/SmolLM2-360M-Instruct",
                 "Qwen/Qwen3-0.6B"]:
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map="auto")
    kw = {"enable_thinking": False} if "Qwen3" in model_id else {}
    hits = {"sum": [], "mean": [], "letter": []}
    with hw.peak() as peak:
        for ex in arc:
            gold = ex["choices"]["label"].index(ex["answerKey"])
            prompt = f"Question: {ex['question']}\nAnswer:"
            s = choice_logprobs(model, tok, prompt,
                                ex["choices"]["text"])
            best_sum, best_mean = s.argmax(0).tolist()
            hits["sum"].append(best_sum == gold)
            hits["mean"].append(best_mean == gold)
            letter = letter_choice(model, tok, ex, **kw)
            hits["letter"].append(letter == ex["answerKey"])
    rows.append([model_id.split("/")[1]]
                + [sum(h) / len(h) for h in hits.values()])
    saved[model_id] = {**hits, "seconds": peak.seconds,
                       "gpu_mb": peak.gpu_mb}
    where = f"{model.device}, {model.dtype}"
    del model
    hw.free()                       # before the next model loads
print(where, "| 100 ARC-Easy test questions")
show.table(rows, headers=["model", "sum", "mean", "letter"],
           floats=2)

lantern.work("ch51/arc.json").write_text(json.dumps(saved))
