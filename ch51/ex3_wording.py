"""Exercise 3: a second wording of the style question."""
from statistics import mean

from transformers import AutoModelForCausalLM, AutoTokenizer

from ch51.judge import STYLE_QUESTION, p_yes
from lantern import data

CHECKLIST = (
    "Check this support reply against five rules.\n"
    "1. At most 60 words.\n2. No greeting, no closing phrase.\n"
    "3. The answer comes first.\n"
    "4. Amounts are written like USD 5.95.\n"
    "5. The last line is only a source tag like [hb-007].\n\n"
    "Reply:\n{reply}\n\nIs any rule broken? Answer yes or no.")
pairs = data.preferences()[-80:]
style = ([(p["chosen"], True) for p in pairs[:40]]
         + [(p["rejected"], False) for p in pairs[40:]])
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B",
                                             device_map="auto")
for name, question, yes_means_ok in (("original", STYLE_QUESTION, True),
                                     ("checklist", CHECKLIST, False)):
    ps = p_yes(model, tok, [question.format(reply=t) for t, _ in style])
    verdict = [(p > 0.5) == yes_means_ok for p in ps]   # True = ok
    agree = sum(v == ok for v, (_, ok) in zip(verdict, style))
    print(f"{name:9}: agrees on {agree} of 80; mean P(yes) good "
          f"{mean(ps[:40]):.2f}, worse {mean(ps[40:]):.2f}")
