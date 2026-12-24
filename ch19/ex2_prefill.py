# Answer to Exercise 2 of Chapter 19: s5_json.py with the reply prefilled as
# {"intent": " (continue_final_message=True). GPU, about 2 minutes.
from typing import Literal

from pydantic import BaseModel, ValidationError
from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern.data
from lantern import show

test = lantern.data.tickets("test")
tickets = ([t for t in test if t["order_id"]][:15]
           + [t for t in test if not t["order_id"]][:15])
repo = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, device_map="auto")
PREFILL = '{"intent": "'
SYSTEM = ("Extract fields from a customer message of an "
          "outdoor gear shop. Reply with one JSON object and "
          'nothing else, with the keys "intent" (one of: '
          + ", ".join(lantern.data.LABELS) + '), "order_id" (a'
          ' string like "LL-48213", or null when the message '
          'names no order) and "urgent" (true or false).')


class TicketFields(BaseModel):
    intent: Literal["shipping", "returns", "refund", "defect",
                    "product_question", "order_change", "account",
                    "other"]
    order_id: str | None
    urgent: bool


def ask(msgs):
    enc = tok.apply_chat_template(
        msgs + [{"role": "assistant", "content": PREFILL}],
        continue_final_message=True, enable_thinking=False,
        return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=80, do_sample=False)
    new = out[0, enc["input_ids"].shape[1]:]
    return PREFILL + tok.decode(new, skip_special_tokens=True)


enc = tok.apply_chat_template(
    [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
     {"role": "assistant", "content": PREFILL}],
    continue_final_message=True, enable_thinking=False, tokenize=False)
print("prompt ends:", repr(enc[-40:]))
n = dict.fromkeys(["valid", "intent", "order_id", "urgent"], 0)
for t in tickets:
    reply = ask([{"role": "system", "content": SYSTEM},
                 {"role": "user", "content": t["text"]}])
    try:
        obj = TicketFields.model_validate_json(reply)
    except ValidationError as e:
        err = e.errors()[0]
        show.say(f"{show.cut(show.safe(repr(reply)), 34)} -> {show.cut(err['msg'], 26)}")
        continue
    n["valid"] += 1
    n["intent"] += obj.intent == t["label"]
    n["order_id"] += obj.order_id == t["order_id"]
    n["urgent"] += obj.urgent == (t["priority"] == "urgent")
show.say(f"{n} of {len(tickets)}")
