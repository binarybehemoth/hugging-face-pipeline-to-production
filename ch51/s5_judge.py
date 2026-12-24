import re
from statistics import mean

from transformers import AutoModelForCausalLM, AutoTokenizer

from ch51.judge import FACT_QUESTION, STYLE_QUESTION, p_yes
from lantern import data

pairs = data.preferences()[-80:]      # 40 good, 40 made worse
style = ([(p["chosen"], True) for p in pairs[:40]]
         + [(p["rejected"], False) for p in pairs[40:]])
rule = sum(data.check_style(t)["ok"] == ok for t, ok in style)
NUM = re.compile(r"(?<![\w-])(\d+)(\.\d+)?")   # not LL-10000
answers = [r["answer"] for r in data.qa("test")
           if NUM.search(r["answer"])][:40]
facts = []                       # (reference, reply, same facts?)
for i, ref in enumerate(answers):
    changed = NUM.sub(lambda m: f"{int(m[1]) + 3}{m[2] or ''}",
                      ref, count=1)        # first number + 3
    same = i % 2 == 0                      # every second changed
    facts.append((ref, ref if same else changed, same))
print(f"check_style agrees with the labels on {rule} of 80")
print(f"fact items: {len(facts)}, {len(facts) // 2} changed")

for model_id in ["Qwen/Qwen3-0.6B",
                 "HuggingFaceTB/SmolLM2-360M-Instruct"]:
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map="auto")
    ps = p_yes(model, tok, [STYLE_QUESTION.format(reply=t)
                            for t, _ in style])
    asks = [FACT_QUESTION.format(reference=f, reply=r)
            for f, r, _ in facts]
    pf = p_yes(model, tok, asks)
    agree = sum((p > 0.5) == ok for p, (_, ok) in zip(ps, style))
    right = sum((p > 0.5) == f[2] for p, f in zip(pf, facts))
    caught = sum(p <= 0.5 for p in pf[1::2])   # changed replies
    print(model_id.split("/")[1])
    print(f"  style: agrees on {agree} of 80; mean P(yes) good"
          f" {mean(ps[:40]):.2f}, worse {mean(ps[40:]):.2f}")
    print(f"  facts: right on {right} of 40, caught {caught} of"
          " 20 changes; mean P(yes)")
    print(f"    same facts {mean(pf[0::2]):.2f},"
          f" one number changed {mean(pf[1::2]):.2f}")
