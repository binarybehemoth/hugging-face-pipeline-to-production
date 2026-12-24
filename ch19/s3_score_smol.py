from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern.data
from ch19.agent import (CASE_IDS, RESPONSE_TEMPLATE,
                        score_first_call, step)
from lantern import hw, shop, show

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, device_map="auto")
print(model.device, model.dtype, "| template reads tools:",
      "tools" in tok.chat_template)
gold = {case["id"]: case for case in lantern.data.tool_calls()}

with hw.peak() as p:
    res = score_first_call(model, tok, [gold[i] for i in CASE_IDS])
show.kv(res)
print(p)
for cid in ("TC-001", "TC-002", "TC-013"):
    msgs = gold[cid]["messages"][:2]
    reply = step(model, tok, msgs, shop.TOOLS, RESPONSE_TEMPLATE)
    calls = reply.get("tool_calls")
    shown = calls[0]["function"] if calls else reply["content"]
    show.say(f"{cid}: {show.cut(show.safe(str(shown)), 56)}")
