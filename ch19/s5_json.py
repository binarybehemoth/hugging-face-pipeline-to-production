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
model = AutoModelForCausalLM.from_pretrained(repo,
                                             device_map="auto")


def ask(msgs):
    enc = tok.apply_chat_template(
        msgs, add_generation_prompt=True, enable_thinking=False,
        return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=80,
                         do_sample=False)
    new = out[0, enc["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True)


SYSTEM = ("Extract fields from a customer message of an "
          "outdoor gear shop. Reply with one JSON object and "
          'nothing else, with the keys "intent" (one of: '
          + ", ".join(lantern.data.LABELS) + '), "order_id" (a'
          ' string like "LL-48213", or null when the message '
          'names no order) and "urgent" (true or false).')


def check(reply):
    try:
        return TicketFields.model_validate_json(reply), None
    except ValidationError as e:
        err = e.errors()[0]
        where = ".".join(map(str, err["loc"])) or "json"
        return None, f"{where}: {err['msg']}"


class TicketFields(BaseModel):
    intent: Literal["shipping", "returns", "refund", "defect",
                    "product_question", "order_change", "account",
                    "other"]
    order_id: str | None
    urgent: bool


n = dict.fromkeys(["valid", "after_retry", "intent", "order_id",
                   "urgent"], 0)
for t in tickets:
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": t["text"]}]
    reply = ask(msgs)
    obj, err = check(reply)
    n["valid"] += obj is not None
    if err:                         # one retry with the error
        show.say(f"{show.cut(show.safe(repr(reply)), 30)} -> "
                 f"{show.cut(err, 30)}")
        msgs += [{"role": "assistant", "content": reply},
                 {"role": "user", "content": f"Not valid: {err}. "
                  "Reply with the corrected JSON object only."}]
        obj, err = check(ask(msgs))
    if obj:
        n["after_retry"] += 1
        n["intent"] += obj.intent == t["label"]
        n["order_id"] += obj.order_id == t["order_id"]
        n["urgent"] += obj.urgent == (t["priority"] == "urgent")
show.say(f"{n} of {len(tickets)}")
