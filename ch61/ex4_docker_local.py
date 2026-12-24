"""Exercise 4: run the Docker Space's app.py locally with uvicorn (port 21611), as the container's CMD would."""
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
from huggingface_hub import SpaceCard

from ch38.router import ensure_router

folder = Path(__file__).parent / "docker"
SpaceCard.load(folder / "README.md").validate(repo_type="space")
print("README valid:", sorted(p.name for p in folder.iterdir()
                              if not p.name.startswith("__")))
env = dict(os.environ, MODEL_DIR=str(ensure_router()))
proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app",
                         "--host", "127.0.0.1", "--port", "21611"],
                        cwd=folder, env=env, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL)
try:
    for _ in range(120):
        try:
            r = httpx.post("http://127.0.0.1:21611/route",
                           json={"text": "Where is order LL-48213?"})
            break
        except httpx.HTTPError:
            time.sleep(1)
    print(r.status_code, r.json())
finally:
    proc.terminate()
    proc.wait(10)
