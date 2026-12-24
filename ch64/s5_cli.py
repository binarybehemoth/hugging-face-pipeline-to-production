import os
import subprocess

from lantern.show import cut, safe, say

ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}
for args in (["papers", "read", "2502.02737", "--max-chars=120"],
             ["models", "info", "no-such-user/no-model"]):
    p = subprocess.run(["hf", *args], capture_output=True,
                       encoding="utf-8", env=ENV)
    first = (p.stdout.splitlines() or ["(nothing)"])[0]
    print("exit", p.returncode, "| stdout:", cut(safe(first), 42))
    say(p.stderr.strip())
