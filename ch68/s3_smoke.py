import json

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          AutoModelForSequenceClassification)

import lantern

GOLDEN = lantern.work("ch68/golden.json")
CLF = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
LM = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVIEWS = ["The tent kept us dry all night.",
           "It arrived on Tuesday."]
ASK = [{"role": "user", "content": "Name one item for a hike."}]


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
            "reply": tok.decode(reply, skip_special_tokens=True)}


if not GOLDEN.exists():
    GOLDEN.write_text(json.dumps(outputs(torch.float32)))
gold = json.loads(GOLDEN.read_text())
for dtype in (torch.float32, "auto"):
    now = outputs(dtype)
    d = max(abs(a - b) for k in ("clf", "lm")
            for a, b in zip(gold[k], now[k]))
    same = now["reply"] == gold["reply"]
    ok = d <= 1e-3 and same
    print(f"{str(dtype):14} max change {d:.3f}, same reply:"
          f" {same} -> {'pass' if ok else 'FAIL'}")
    print("   ", now["reply"])
