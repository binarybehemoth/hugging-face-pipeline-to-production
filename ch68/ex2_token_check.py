import json

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          AutoModelForSequenceClassification)

import lantern

GOLDEN = lantern.work("ch68/golden-ex2.json")   # not the chapter's
CLF = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
LM = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVIEWS = ["The tent kept us dry all night.",
           "It arrived on Tuesday."]
ASK = [{"role": "user", "content": "Name one item for a hike."}]
SENTENCE = "Where is order LL-48213? The Ridge 2 tent was due Friday."


@torch.inference_mode()
def outputs(dtype):
    clf = AutoModelForSequenceClassification.from_pretrained(
        CLF, dtype=dtype)
    enc = AutoTokenizer.from_pretrained(CLF)(
        REVIEWS, padding=True, return_tensors="pt")
    lm = AutoModelForCausalLM.from_pretrained(LM, dtype=dtype)
    tok = AutoTokenizer.from_pretrained(LM)
    ask = tok.apply_chat_template(ASK, add_generation_prompt=True,
                                  return_tensors="pt")
    out = lm.generate(**ask, max_new_tokens=12, do_sample=False)
    reply = out[0, ask["input_ids"].shape[1]:]
    return {"clf": clf(**enc).logits.flatten().tolist(),
            "lm": lm(**ask).logits[0, -1].topk(3).values.tolist(),
            "reply": tok.decode(reply, skip_special_tokens=True),
            "ids": tok(SENTENCE)["input_ids"]}


first = not GOLDEN.exists()
if first:
    GOLDEN.write_text(json.dumps(outputs(torch.float32)))
gold = json.loads(GOLDEN.read_text())
print("golden written now" if first else "golden from an earlier run",
      f"({len(gold['ids'])} token ids)")
for dtype in (torch.float32, "auto"):
    now = outputs(dtype)
    d = max(abs(a - b) for k in ("clf", "lm")
            for a, b in zip(gold[k], now[k]))
    same = now["reply"] == gold["reply"]
    ids = now["ids"] == gold["ids"]
    ok = d <= 1e-3 and same and ids
    print(f"{str(dtype):14} max change {d:.3f}, same reply: {same},"
          f" same ids: {ids} -> {'pass' if ok else 'FAIL'}")
