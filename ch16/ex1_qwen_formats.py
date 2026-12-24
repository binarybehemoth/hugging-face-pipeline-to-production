"""Exercise 16.1: the five layouts of s1_wrong_format.py, asked of Qwen3-0.6B."""
from statistics import median

from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import data, show

repo = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, device_map="auto")
print(model.device, model.dtype)
SYSTEM = ("You are the assistant of Larch & Lantern, an outdoor"
          " gear shop. Answer in one short sentence.")
questions = [c["messages"][1]["content"]
             for c in data.chats("test")[:10]]


def chatml(q, gen=True):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": q}]
    return tok.apply_chat_template(msgs, tokenize=False,
                                   add_generation_prompt=gen,
                                   enable_thinking=False)


formats = {
    "own template": chatml,
    "no generation prompt": lambda q: chatml(q, gen=False),
    "plain text": lambda q: f"{SYSTEM}\n\n{q}",
    "Llama 2": lambda q: (f"<s>[INST] <<SYS>>\n{SYSTEM}\n"
                          f"<</SYS>>\n\n{q} [/INST]"),
    "Zephyr": lambda q: (f"<|system|>\n{SYSTEM}</s>\n<|user|>\n"
                         f"{q}</s>\n<|assistant|>\n")}
debris = ("<|im_start|>", "[INST]", "<|user|>", "<|assistant|>",
          "<think>")
rows = []
for name, fmt in formats.items():
    row = {"format": name, "empty": 0, "cut": 0, "debris": 0}
    words = []
    for q in questions:
        enc = tok(fmt(q), add_special_tokens=False,
                  return_tensors="pt").to(model.device)
        out = model.generate(**enc, max_new_tokens=48,
                             do_sample=False)
        new = out[0, enc["input_ids"].shape[1]:]
        reply = tok.decode(new, skip_special_tokens=True).strip()
        row["empty"] += not reply
        row["cut"] += len(new) == 48
        row["debris"] += any(d in tok.decode(new) for d in debris)
        words.append(len(reply.split()))
    rows.append(row | {"median words": median(words)})
show.table(rows, floats=1)
