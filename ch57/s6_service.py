import asyncio
import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)

from ch38.router import ensure_router
from lantern import hw

DEVICE = os.environ.get("ROUTER_DEVICE") or hw.device()
tok = AutoTokenizer.from_pretrained(ensure_router())
model = AutoModelForSequenceClassification.from_pretrained(
    ensure_router()).to(DEVICE).eval()


class Ticket(BaseModel):
    text: str


@torch.inference_mode()
def classify(texts: list[str]) -> list[dict]:
    """One padded forward pass for a list of tickets."""
    enc = tok(texts, padding=True, truncation=True, max_length=128,
              return_tensors="pt").to(DEVICE)
    scores, ids = model(**enc).logits.softmax(-1).max(-1)
    return [{"label": model.config.id2label[int(i)],
             "score": round(float(s), 3)}
            for s, i in zip(scores, ids)]


naive = FastAPI()


@naive.post("/route")
def route_naive(ticket: Ticket):   # plain def: run in a thread pool
    return classify([ticket.text])[0]


MAX_BATCH, MAX_WAIT = 16, 0.010        # requests, seconds
sizes = []                             # batch sizes, for /stats


async def batcher(queue: asyncio.Queue):
    loop = asyncio.get_running_loop()
    while True:
        items = [await queue.get()]           # wait for the first
        end = loop.time() + MAX_WAIT
        while len(items) < MAX_BATCH:         # then a little more
            try:
                items.append(await asyncio.wait_for(
                    queue.get(), end - loop.time()))
            except TimeoutError:
                break
        sizes.append(len(items))
        texts = [text for text, _ in items]
        try:                                  # off the event loop
            results = await asyncio.to_thread(classify, texts)
        except Exception as error:            # fail all, not hang
            results = [error] * len(items)
        for (_, future), result in zip(items, results):
            if future.done():                 # the client left
                continue
            if isinstance(result, Exception):
                future.set_exception(result)
            else:
                future.set_result(result)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.queue = asyncio.Queue()
    task = asyncio.create_task(batcher(app.state.queue))
    yield                                     # the app runs here
    task.cancel()


batched = FastAPI(lifespan=lifespan)


@batched.post("/route")
async def route_batched(ticket: Ticket):
    future = asyncio.get_running_loop().create_future()
    await batched.state.queue.put((ticket.text, future))
    return await future


@batched.get("/stats")
def stats():
    return {"batches": len(sizes), "max": max(sizes, default=0),
            "mean": round(sum(sizes) / max(len(sizes), 1), 1)}
