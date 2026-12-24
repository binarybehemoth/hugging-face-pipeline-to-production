"""Companion file of 17.6 (output described in the text, not printed):
three questions one at a time, then as one batch padded on the right,
on the left, and on the left without the attention mask."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import show

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)
questions = ["What is a tent footprint?",
             "My stove does not light at high altitude and I "
             "have tried two canisters; what should I check "
             "first?",
             "Name one knot for guy lines."]
chats = [[{"role": "user", "content": q}] for q in questions]

def answer(batch):                  # greedy: SmolLM2's default
    out = model.generate(**batch, max_new_tokens=20)
    new = out[:, batch["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True)

alone = [answer(tok.apply_chat_template(c, return_tensors="pt",
                add_generation_prompt=True))[0] for c in chats]
print("loaded with padding_side =", repr(tok.padding_side))
for side, keep_mask in (("right", True), ("left", True),
                        ("left", False)):
    tok.padding_side = side
    batch = tok.apply_chat_template(chats, padding=True,
                                    add_generation_prompt=True,
                                    return_tensors="pt")
    if keep_mask:
        mask = batch["attention_mask"][0].tolist()
        print(f"{side:5} mask", "".join(map(str, mask)))
    else:
        del batch["attention_mask"]
    replies = answer(batch)
    same = [r == a for r, a in zip(replies, alone)]
    print(f"{side:5} mask={keep_mask!s:5} same as alone:", same)
    print("   first reply:", show.cut(repr(show.safe(replies[0])), 48))
