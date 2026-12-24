from transformers import AutoModelForCausalLM, AutoTokenizer

from ch44.lora import replies, style_report, test_chats
from ch46.assistant import MODEL_ID, ensure_assistant
from lantern import hw, show

hw.cap_gpu_memory()
folder = ensure_assistant()           # work/ch46/assistant-merged
tok = AutoTokenizer.from_pretrained(folder)
prompts, refs = test_chats()          # 100 held-out questions
general = ["Which planet is closest to the sun?",
           "What is 12 times 7?",
           "Translate 'thank you' into Spanish.",
           "Name three primary colors.",
           "Write one sentence about the moon."]
plain = [[{"role": "user", "content": q}] for q in general]
shop, other, scores = {}, {}, {}
for name, path in (("base", MODEL_ID), ("assistant", folder)):
    model = AutoModelForCausalLM.from_pretrained(
        path, device_map="auto")
    shop[name] = replies(model, tok, prompts)
    other[name] = replies(model, tok, plain, max_new_tokens=48)
    scores[name] = style_report(shop[name], refs)
print(model.device, model.dtype)
show.table([[k, scores["base"][k], scores["assistant"][k]]
            for k in scores["base"]], floats=2,
           headers=["on 100 test chats", "base", "assistant"])

for i in (0, 3):
    print(f"-- test chat {i}; the reference:")
    show.say(show.safe(refs[i]).replace("\n", " | "), indent="  ")
    text = show.safe(shop["assistant"][i]).replace("\n", " | ")
    show.say("assistant: " + text, indent="  ")
print("-- general questions, no system prompt")
for q, b, a in zip(general, other["base"], other["assistant"]):
    print(q)
    for who, text in (("base", b), ("tuned", a)):
        text = show.safe(text).replace("\n", " | ")
        print(f"  {who:5}:", show.cut(text, 56))
refusals = {k: sum(t.startswith("I can't") for t in texts)
            for k, texts in other.items()}
print("replies that refuse:", refusals)

# 46.10: the same assistant, prompted as plain text (no template)
raw = [f"{p[0]['content']}\n\n{p[1]['content']}\n"
       for p in prompts]
tok.padding_side, outs = "left", []
for i in range(0, len(raw), 16):
    enc = tok(raw[i:i + 16], return_tensors="pt",
              padding=True).to(model.device)
    ids = model.generate(**enc, do_sample=False,
                         max_new_tokens=96)
    outs += tok.batch_decode(ids[:, enc["input_ids"].shape[1]:],
                             skip_special_tokens=True)
broken = style_report([o.strip() for o in outs], refs)
print("without the template: house style",
      f"{broken['house style']:.2f}, tag on last line",
      f"{broken['tag on last line']:.2f}")
show.say("first reply: " + show.cut(
    show.safe(outs[0].strip()).replace("\n", " | "), 100))
