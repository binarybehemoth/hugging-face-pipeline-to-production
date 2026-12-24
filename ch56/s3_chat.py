import os
import subprocess
import sys
from pathlib import Path

from ch46.assistant import ensure_assistant
from ch56.server import local_server
from lantern import data, show

folder = str(ensure_assistant())         # Lantern, tuned in 46.7
typed = "Can I return boots after 40 days?\n!exit\n"
with local_server(folder, port=21563, device="cpu",
                  dtype="float32") as base:
    chat = subprocess.run(
        [sys.executable, "-m", "transformers.cli.transformers",
         "chat", folder, base, "do_sample=False",
         "max_new_tokens=96", "--user", "reader",
         "--system-prompt", data.SYSTEM_PROMPT],
        input=typed, capture_output=True, text=True,
        encoding="utf-8", env={**os.environ, "NO_COLOR": "1",
                               "COLUMNS": "500"})
lines = [line.rstrip().replace(folder, Path(folder).name)
         for line in chat.stdout.splitlines()]
for line in lines[lines.index("<reader>:"):]:
    if line:
        show.say(line)
print("exit code", chat.returncode)
