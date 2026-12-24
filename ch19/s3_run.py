from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern.data
from ch19.agent import CASE_IDS, run_tools, score_first_call
from lantern import hw, shop, show

repo = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             device_map="auto")
print(model.device, model.dtype)
gold = {case["id"]: case for case in lantern.data.tool_calls()}

for cid in ("TC-008", "TC-001"):
    msgs = gold[cid]["messages"][:2]         # system, user
    new = run_tools(model, tok, msgs, shop.TOOLS)
    roles = [m.get("name") or m["role"] for m in new]
    show.say(f"{cid}: {' > '.join(roles)}")
    show.say(show.safe(new[-1]["content"])[:110], indent="  ")

with hw.peak() as p:
    cases = [gold[i] for i in CASE_IDS]
    res = score_first_call(model, tok, cases)
show.say(", ".join(f"{k} {v}" for k, v in res.items()))
print(p)
