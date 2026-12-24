"""Exercise 1: normalize the log-likelihood by characters."""
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
arc = arc.shuffle(seed=0).select(range(100))


@torch.no_grad()
def choice_sums(model, tok, prompt, choices):
    """Summed log-probability of each choice's tokens."""
    p = tok(prompt)["input_ids"]
    seqs = [p + tok(" " + c)["input_ids"] for c in choices]
    ids = torch.full((len(seqs), max(map(len, seqs))),
                     tok.pad_token_id)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
    logp = model(ids.to(model.device)).logits.float().log_softmax(-1)
    out = []
    for i, s in enumerate(seqs):
        t = torch.tensor(s[len(p):], device=model.device)
        out.append(logp[i, len(p) - 1:len(s) - 1].gather(
            1, t[:, None]).sum().item())
    return out


for model_id in ["HuggingFaceTB/SmolLM2-360M-Instruct",
                 "Qwen/Qwen3-0.6B"]:
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map="auto")
    right = {"sum": 0, "per char": 0}
    for ex in arc:
        texts = ex["choices"]["text"]
        gold = ex["choices"]["label"].index(ex["answerKey"])
        s = choice_sums(model, tok, f"Question: {ex['question']}"
                        "\nAnswer:", texts)
        per_char = [v / len(" " + t) for v, t in zip(s, texts)]
        right["sum"] += max(range(len(s)), key=s.__getitem__) == gold
        right["per char"] += max(range(len(s)),
                                 key=per_char.__getitem__) == gold
    print(model_id.split("/")[1], {k: v / 100 for k, v in right.items()})
    del model
