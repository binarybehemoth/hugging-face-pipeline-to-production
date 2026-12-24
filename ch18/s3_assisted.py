from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import data, hw, show

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             device_map="auto")
draft = AutoModelForCausalLM.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M-Instruct", device_map="auto")
free = "Explain how to choose a sleeping bag for a winter trip."
copy = ("Repeat this text exactly, then stop:\n"
        + data.handbook()[0]["text"][:500])


def run(prompt, n, **kw):
    msgs = [{"role": "user", "content": prompt}]
    enc = tok.apply_chat_template(msgs, return_tensors="pt",
                                  add_generation_prompt=True)
    enc = enc.to(model.device)
    with hw.peak() as p:
        out = model.generate(**enc, max_new_tokens=n,
                             do_sample=False, **kw)
    new = out[0, enc["input_ids"].shape[1]:].tolist()
    return len(new) / p.seconds, new


run(free, 4, assistant_model=draft)                  # warm-up
rows = []
for task, prompt, n in [("free", free, 60), ("copy", copy, 80)]:
    base, ref = run(prompt, n)
    for way, kw in [("plain", {}),
                    ("assistant", {"assistant_model": draft}),
                    ("lookup", {"prompt_lookup_num_tokens": 3})]:
        rate, new = run(prompt, n, **kw) if kw else (base, ref)
        same = next((i for i, (a, b) in enumerate(zip(ref, new))
                     if a != b), len(ref))
        rows.append({"task": task, "method": way, "tok/s": rate,
                     "same as plain": f"{same} of {len(ref)}"})
show.table(rows, floats=1)
