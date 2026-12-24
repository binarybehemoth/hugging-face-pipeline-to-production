import json

import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern
from ch46.assistant import ensure_assistant
from ch48.retriever import ensure_retriever
from ch50.metrics import bootstrap_ci
from ch70.search import HandbookSearch, tally
from lantern import data, hw, show

hs = HandbookSearch(ensure_retriever())
val = [hs.search(r["question"])[0]["score"]     # 100 answerable
       for r in data.qa("validation")]          # questions
gold = data.questions()
top = np.array([hs.search(q["question"])[0]["score"]
                for q in gold])
ok = np.array([bool(q["doc_ids"]) for q in gold])
for share in (0.05, 0.10, 0.20):
    tau = float(np.quantile(val, share))
    print(f"{share:.0%} given up: threshold {tau:5.2f},"
          f" kept {(top[ok] >= tau).sum()}/72,"
          f" refused {(top[~ok] < tau).sum()}/8")
hs.threshold = float(np.quantile(val, 0.10))
rows, right = [], {}
for name, model_id, kw in [
        ("Qwen3-0.6B", "Qwen/Qwen3-0.6B",
         {"enable_thinking": False}),
        ("360M assistant", str(ensure_assistant()), {})]:
    tok = AutoTokenizer.from_pretrained(model_id,
                                        padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map="auto")
    with hw.peak() as peak:
        res = hs.answer([q["question"] for q in gold], model, tok,
                        **kw)
    n = tally(res, gold)
    right[name] = [r["tag"] in q["doc_ids"]
                   for r, q in zip(res, gold) if q["doc_ids"]]
    rows.append({"generator": name, "right": n["right"],
                 "faithful": n["faithful"], "facts": n["facts"],
                 "refused": f"{n['refused']}+"
                            f"{n['refused_unanswerable']}",
                 "s/q": round(peak.seconds / 80, 1),
                 "peak MB": round(peak.gpu_mb)})
    lantern.work(f"ch70/answers-{name[:4]}.json").write_text(
        json.dumps(res), encoding="utf-8")
    del model
    hw.free()
show.table(rows)


def rate(t, p):                     # share of right tags
    return float(p.mean())


a, b = right["Qwen3-0.6B"], right["360M assistant"]
ci = bootstrap_ci(a, a, metric=rate)
d = bootstrap_ci(a, a, metric=rate, y_pred_b=b)
print(f"right tag, Qwen3: {ci['value']:.2f}"
      f" (95% interval {ci['low']:.2f}-{ci['high']:.2f})")
print(f"Qwen3 - 360M: {d['diff']:+.2f}"
      f" ({d['low']:+.2f} to {d['high']:+.2f})")
