"""House style of Lantern under five generation settings (Table 17.3).

20 test questions of lantern.data.chats("test"), batches of 10, left
padding, at most 90 new tokens, each model in its default data type on
the GPU (bfloat16). Counts out of 20 replies: short (at most 60 words),
tag (ends with a source tag such as [hb-007]), ok (every rule of
lantern.data.check_style passes).
"""
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from lantern import data, show

SETTINGS = [
    ("no system prompt", False, {"do_sample": False}),
    ("SYSTEM_PROMPT, greedy", True, {"do_sample": False}),
    ("T=0.7 top_p=0.9", True,
     {"do_sample": True, "temperature": 0.7, "top_p": 0.9}),
    ("T=1.3", True, {"do_sample": True, "temperature": 1.3}),
    ("repetition_penalty=1.3", True,
     {"do_sample": False, "repetition_penalty": 1.3}),
]
chats = data.chats("test")[:20]
questions = [[m for m in c["messages"] if m["role"] == "user"][0]
             for c in chats]


def replies(model, tok, system, gen):
    extra = {"enable_thinking": False} if "enable_thinking" in (
        tok.chat_template or "") else {}
    convs = [([{"role": "system", "content": data.SYSTEM_PROMPT}]
              if system else []) + [q] for q in questions]
    out_texts = []
    set_seed(0)
    for i in range(0, len(convs), 10):
        enc = tok.apply_chat_template(
            convs[i:i + 10], add_generation_prompt=True, padding=True,
            return_tensors="pt", **extra).to(model.device)
        out = model.generate(**enc, max_new_tokens=90, **gen)
        new = out[:, enc["input_ids"].shape[1]:]
        out_texts += [t.strip() for t in
                      tok.decode(new, skip_special_tokens=True)]
    return out_texts


table = {name: {"setting": name} for name, _, _ in SETTINGS}
for repo, col in (("HuggingFaceTB/SmolLM2-360M-Instruct", "360M"),
                  ("Qwen/Qwen3-0.6B", "Qwen3-0.6B")):
    tok = AutoTokenizer.from_pretrained(repo, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(repo,
                                                 device_map="auto")
    for name, system, gen in SETTINGS:
        texts = replies(model, tok, system, gen)
        checks = [data.check_style(t) for t in texts]
        words = sorted(len(t.split()) for t in texts)[len(texts) // 2]
        short, tag, ok = (sum(c[k] for c in checks)
                          for k in ("short", "source_tag", "ok"))
        table[name][col] = f"{short}/{tag}/{ok}, {words} w"
    print(repo, model.device, model.dtype)
    del model
print("short / tag / ok of 20 replies, median words")
show.table(list(table.values()))
