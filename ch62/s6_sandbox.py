"""Run code a model wrote, away from your machine (paid)."""
from huggingface_hub import Sandbox

code = "print(round(129.00 - 6.95, 2))"    # written by an agent
with Sandbox.create(image="python:3.12", network="none",
                    idle_timeout="5m") as sbx:
    sbx.files.write("/sbx/home/task.py", code)
    r = sbx.run("python /sbx/home/task.py", timeout=60,
                check=False)
    print(r.exit_code, r.stdout.strip(), r.duration_ms, "ms")
