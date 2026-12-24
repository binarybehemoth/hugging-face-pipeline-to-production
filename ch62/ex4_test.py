"""Answer 4: test the routing Job's script locally on 100 tickets."""
import json
import subprocess
import sys

import lantern
from ch54.export import ensure_onnx
from lantern import data

work = lantern.work("ch62/ex4")
inp = work / "input"
inp.mkdir(exist_ok=True)
with open(inp / "tickets.jsonl", "w", encoding="utf-8") as f:
    for r in data.tickets("test")[:100]:
        f.write(json.dumps({"id": r["id"], "text": r["text"],
                            "label": r["label"]}) + "\n")
(work / "out" / "report.jsonl").unlink(missing_ok=True)
cmd = [sys.executable, "ex4_route_job.py", "--model", str(ensure_onnx()),
       "--input", str(inp / "tickets.jsonl"), "--out", str(work / "out")]
r = subprocess.run(cmd, capture_output=True, text=True)
print("exit code", r.returncode)
print(r.stdout.strip() or r.stderr[-500:])
