import json
import re
import time

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern
from lantern import hw, show

gsm = load_dataset("openai/gsm8k", "main", split="test")
gsm = gsm.select(range(50))
gold = [a.split("####")[-1].strip().replace(",", "")
        for a in gsm["answer"]]
SHOT = [{"role": "user", "content": "A tent costs USD 120 and a "
         "stove USD 45. What do the two cost together?"},
        {"role": "assistant",
         "content": "120 + 45 = 165. The answer is 165."}]
ASK = "\nWork it out, then end with 'The answer is <number>.'"
STRICT = re.compile(r"answer is:?\s*\$?(-?[\d,]*\.?\d+)")
LOOSE = re.compile(r"answer is[^\w-]*(-?[\d,]*\.?\d+)")
NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def extract(reply, pattern):
    """The number after the pattern, else the last number."""
    found = pattern.findall(reply)
    if found:
        return found[-1].replace(",", ""), True
    numbers = NUMBER.findall(reply) or [""]
    return numbers[-1].replace(",", "").rstrip("."), False


saved = {}
for model_id in ["HuggingFaceTB/SmolLM2-360M-Instruct",
                 "Qwen/Qwen3-0.6B"]:
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"           # new tokens on the right
    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map="auto")
    kw = {"enable_thinking": False} if "Qwen3" in model_id else {}
    replies, t0 = [], time.perf_counter()
    for i in range(0, len(gsm), 16):
        chats = [SHOT + [{"role": "user", "content": q + ASK}]
                 for q in gsm["question"][i:i + 16]]
        enc = tok.apply_chat_template(
            chats, add_generation_prompt=True, padding=True,
            return_tensors="pt", **kw).to(model.device)
        out = model.generate(**enc, do_sample=False,
                             max_new_tokens=256,
                             pad_token_id=tok.pad_token_id)
        replies += tok.batch_decode(
            out[:, enc["input_ids"].shape[1]:],
            skip_special_tokens=True)
    seconds = time.perf_counter() - t0
    print(f"{model_id.split('/')[1]}, right of 50:")
    for name, pattern in (("strict", STRICT), ("loose", LOOSE)):
        got = [extract(r, pattern) for r in replies]
        right = [p == g for (p, _), g in zip(got, gold)]
        found = sum(f for _, f in got)
        print(f"  {name}: {sum(right)} (pattern found in {found})")
    i = right.index(False)              # the first miss, loose rule
    tail = show.safe(replies[i][-80:]).replace("\n", " ")
    show.say(f"gold {gold[i]}, read {got[i][0]}: ...{tail}",
             indent="  ")
    saved[model_id] = {"right": right, "seconds": seconds}
    del model
    hw.free()

lantern.work("ch51/gsm8k.json").write_text(json.dumps(saved))
