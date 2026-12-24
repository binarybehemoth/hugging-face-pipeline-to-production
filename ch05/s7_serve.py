import threading
import time

import httpx
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

import lantern

clf = pipeline("text-classification", device="cpu",
               model=str(lantern.work("ch05/router")))
app = FastAPI(title="Larch & Lantern ticket router")

class Ticket(BaseModel):
    text: str

@app.post("/route")
def route(ticket: Ticket):
    best = clf(ticket.text, truncation=True)[0]
    return {"label": best["label"],
            "score": round(best["score"], 3)}

server = uvicorn.Server(uvicorn.Config(
    app, host="127.0.0.1", port=21050, log_level="warning"))
thread = threading.Thread(target=server.run, daemon=True)
thread.start()
try:
    while not server.started:
        time.sleep(0.05)
    url = "http://127.0.0.1:21050"
    with httpx.Client(base_url=url) as client:
        for text in ["Where is LL-48213? It was due on Friday.",
                     "The zipper on my new tent broke at once.",
                     "Can I change the address before it ships?"]:
            r = client.post("/route", json={"text": text})
            ms = r.elapsed.total_seconds() * 1000
            print(r.status_code, r.json(), f"{ms:.0f} ms")
        r = client.post("/route", json={"txt": "misspelled key"})
        print(r.status_code, r.json()["detail"][0]["msg"])
finally:
    server.should_exit = True
    thread.join(timeout=10)
print("server stopped:", not thread.is_alive())
