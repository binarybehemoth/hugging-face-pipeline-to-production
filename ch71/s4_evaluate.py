import json

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern
from ch44.lora import replies, test_chats
from ch45.qlora import ensure_qlora, load_4bit
from ch46.assistant import ensure_assistant
from ch50.metrics import bootstrap_ci
from ch51.judge import style_and_content, token_f1
from lantern import hw, show

prompts, refs = test_chats()                # the 100 test chats
out, secs = {}, {}
model, tok = load_4bit()                    # base 1.7B in NF4
with hw.Timer() as t:
    out["base 1.7B"] = replies(model, tok, prompts)
secs["base 1.7B"] = t.seconds
model = PeftModel.from_pretrained(model, ensure_qlora())
with hw.Timer() as t:
    out["tuned 1.7B"] = replies(model, tok, prompts)
secs["tuned 1.7B"] = t.seconds
del model
hw.free()
small = ensure_assistant()                  # Chapter 46's 360M
model = AutoModelForCausalLM.from_pretrained(small,
                                             device_map="auto")
tok = AutoTokenizer.from_pretrained(small)
with hw.Timer() as t:
    out["tuned 360M"] = replies(model, tok, prompts)
secs["tuned 360M"] = t.seconds
lantern.work("ch71/eval.json").write_text(json.dumps(out))

def mean(_, values):            # bootstrap_ci passes two arrays
    return float(values.mean())


f1 = {k: [token_f1(r, f) for r, f in zip(v, refs)]
      for k, v in out.items()}
rows = []
for name, texts in out.items():
    s = style_and_content(texts, refs)
    ci = bootstrap_ci(f1[name], f1[name], metric=mean)
    rows.append({"model": name, "style": s["style_ok"],
                 "tag": s["tag_right"], "refused": s["refused"],
                 "token F1 (95% CI)": f"{ci['value']:.2f}"
                 f" ({ci['low']:.2f}-{ci['high']:.2f})",
                 "s": round(secs[name])})
show.table(rows, floats=2)
d = bootstrap_ci(f1["tuned 1.7B"], f1["tuned 1.7B"], metric=mean,
                 y_pred_b=f1["tuned 360M"])
print(f"F1 1.7B - 360M: {d['diff']:+.3f}"
      f" ({d['low']:+.3f} to {d['high']:+.3f})")
show.say("Q: " + prompts[0][-1]["content"])
for name in ("base 1.7B", "tuned 1.7B"):
    show.say(f"{name}: " + show.safe(out[name][0]), indent="  ")
