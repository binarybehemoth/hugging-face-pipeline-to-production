"""Run the Job's script here, for two steps, before paying."""
import ast
import subprocess
import sys

import lantern
from lantern import data, hw, show

out = lantern.work("ch62/local-test")
cmd = [sys.executable, "train_sft_job.py",
       "--model", "HuggingFaceTB/SmolLM2-135M-Instruct",
       "--data", str(data.path("chats")),
       "--out", str(out), "--max-steps", "2"]
with hw.Timer() as t:
    r = subprocess.run(cmd, capture_output=True, text=True)
print("exit code", r.returncode, f"after {t.seconds:.0f} s")
for line in r.stdout.splitlines():
    if line.startswith("{"):                # a log record
        rec = ast.literal_eval(line)
        print({k: v for k, v in rec.items()
               if "loss" in k or k == "train_runtime"})
    else:
        show.say(line)
