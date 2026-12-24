import json
import re

import lantern
from lantern.show import cut, say


def redact(text):                  # order ids, tracking numbers
    text = re.sub(r"\bLL-\d{5}\b", "LL-XXXXX", text or "")
    return re.sub(r"\b[A-Z]{2}\d{10}\b", "<tracking>", text)


run = json.loads(lantern.work("ch64/run.json").read_text("utf-8"))
ids = {}                           # long call ids -> c1, c2, ...
rows = [{"type": "session", "harness": "larch-desk",
         "id": "desk-001", "name": "Where is my parcel?"}]
for m in run:
    msg = {"role": m["role"], "content": redact(m.get("content"))}
    for c in m.get("tool_calls") or []:
        ids[c["id"]] = f"c{len(ids) + 1}"
        f = c["function"]          # arguments: a JSON string
        msg["toolCalls"] = [{"id": ids[c["id"]], "function": {
            "name": f["name"],
            "arguments": redact(f["arguments"])}}]
    if m.get("tool_call_id"):
        msg["toolCallId"] = ids[m["tool_call_id"]]
    rows.append({"type": "message", "message": msg})

path = lantern.work("ch64/traces/desk-001.jsonl")
path.write_text("".join(json.dumps(r) + "\n" for r in rows),
                encoding="utf-8")
lines = path.read_text("utf-8").splitlines()
say(lines[0])
for line in lines[1:]:
    m = json.loads(line)["message"]
    keys = ", ".join(k for k in m if k != "role")
    text = " ".join((m["content"] or str(m["toolCalls"])).split())
    print(f"{m['role']:10}{keys:21}{cut(text, 35)}")
