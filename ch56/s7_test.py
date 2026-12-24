import os
import threading
import time

import httpx
import uvicorn
from openai import OpenAI

from ch56.server import local_server
from s7_proxy import app

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
URL = "http://127.0.0.1:21565/v1"
body = {"model": MODEL, "max_tokens": 12, "temperature": 0,
        "messages": [{"role": "user", "content": "Say hi."}]}
os.environ["LANTERN_KEYS"] = "desk-7f3a,app-91c2"   # two clients

with local_server(MODEL, port=21564, device="cpu", dtype="float32"):
    proxy = uvicorn.Server(uvicorn.Config(
        app, host="127.0.0.1", port=21565, log_level="warning"))
    thread = threading.Thread(target=proxy.run)
    thread.start()
    while not proxy.started:
        time.sleep(0.1)
    for key in (None, "guess", "desk-7f3a"):
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        r = httpx.post(URL + "/chat/completions", json=body,
                       headers=headers, timeout=120)
        reply = r.json()
        if r.status_code == 200:
            reply = reply["choices"][0]["message"]["content"]
        print(f"key {key!s:<10} {r.status_code}", reply)
    client = OpenAI(base_url=URL, api_key="app-91c2")
    stream = client.chat.completions.create(
        model=MODEL, messages=body["messages"], max_tokens=12,
        temperature=0, stream=True)
    print("streamed:", "".join(c.choices[0].delta.content or ""
                               for c in stream if c.choices))
    print("models:", [m.id for m in client.models.list()])
    print("/docs without a key:",
          httpx.get("http://127.0.0.1:21565/docs").status_code)
    proxy.should_exit = True
    thread.join()
