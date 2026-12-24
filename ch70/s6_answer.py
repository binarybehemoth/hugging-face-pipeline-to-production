from transformers import AutoModelForCausalLM, AutoTokenizer

from ch46.assistant import ensure_assistant, generate_reply
from ch48.retriever import ensure_retriever
from ch70.search import HandbookSearch, check, tally
from lantern import data, hw, show

REFUSE = ("Answer only from the handbook passages in the user's "
          "message and end with the tag of the passage you used, "
          "like [hb-007]. If the passages do not answer the "
          "question, reply exactly:\n" + data.REFUSAL)
gold = data.questions()                         # 72 + 8
qs = [q["question"] for q in gold]
hs = HandbookSearch(ensure_retriever())
hs.threshold = float("-inf")                    # model decides
found = [hs.search(q) for q in qs]              # search once
rows, q01 = [], {}


def load(model_id):
    tok = AutoTokenizer.from_pretrained(model_id,
                                        padding_side="left")
    return AutoModelForCausalLM.from_pretrained(
        model_id, device_map="auto"), tok


def record(name, results):
    n = tally(results, gold)
    q01[name] = results[0]["answer"]
    rows.append({"set-up": name, "right": n["right"],
                 "faithful": n["faithful"], "facts": n["facts"],
                 "refused": f"{n['refused']}+"
                            f"{n['refused_unanswerable']}"})


model, tok = load(str(ensure_assistant()))      # Chapter 46
record("360M, no passages",
       [check(q, generate_reply(model, tok, q), []) for q in qs])
record("360M, refusal rule",
       hs.answer(qs, model, tok, rule=REFUSE))
del model
hw.free()
model, tok = load("Qwen/Qwen3-0.6B")
record("Qwen3, refusal rule",
       hs.answer(qs, model, tok, rule=REFUSE,
                 enable_thinking=False))
show.table(rows)
for name, reply in q01.items():
    show.say(f"q01, {name}: "
             + show.safe(reply.replace("\n", " / ")))
