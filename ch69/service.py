"""Chapter 69: the ticket reader as a web service.

Run: uvicorn ch69.service:app --host 127.0.0.1 --port 21690
"""
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

import lantern
from ch65.privacy import redact
from ch69.reader import read_tickets

LOG = lantern.work("ch69/service-log.jsonl")


class Tickets(BaseModel):
    texts: list[str]


@asynccontextmanager
async def lifespan(app: FastAPI):
    read_tickets(["warm up"])     # load both models, then serve
    yield


app = FastAPI(title="Larch & Lantern tickets", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


def scrub(text: str, record: dict) -> str:
    """Text with the reader's ORDER spans and emails masked."""
    ents = sorted(record["entities"], key=lambda e: -e["start"])
    for e in ents:                         # from the end backward
        if e["type"] == "ORDER":
            text = text[:e["start"]] + "[ORDER]" + text[e["end"]:]
    return redact(text, models=False)


@app.post("/tickets")
def tickets(body: Tickets) -> list[dict]:  # in a thread pool
    records = read_tickets(body.texts)
    with LOG.open("a", encoding="utf-8") as log:
        for text, r in zip(body.texts, records):
            log.write(json.dumps({"text": scrub(text, r),
                                  "intent": r["intent"],
                                  "p": r["p"]}) + "\n")
    return records
