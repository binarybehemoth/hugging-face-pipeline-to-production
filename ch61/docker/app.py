"""57.6's micro-batching router service, as the app of a Docker Space."""
import asyncio
import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)

MODEL_DIR = os.getenv("MODEL_DIR", "model")   # filled at build time
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR).eval()
MAX_BATCH, MAX_WAIT = 16, 0.010


class Ticket(BaseModel):
    text: str


@torch.inference_mode()
def classify(texts):
    enc = tok(texts, padding=True, truncation=True, max_length=128,
              return_tensors="pt")
    scores, ids = model(**enc).logits.softmax(-1).max(-1)
    return [{"label": model.config.id2label[int(i)],
             "score": round(float(s), 3)} for s, i in zip(scores, ids)]


async def batcher(queue):
    loop = asyncio.get_running_loop()
    while True:
        items = [await queue.get()]
        end = loop.time() + MAX_WAIT
        while len(items) < MAX_BATCH:
            try:
                items.append(await asyncio.wait_for(queue.get(),
                                                    end - loop.time()))
            except TimeoutError:
                break
        results = await asyncio.to_thread(classify,
                                          [t for t, _ in items])
        for (_, fut), res in zip(items, results):
            if not fut.done():
                fut.set_result(res)


@asynccontextmanager
async def lifespan(app):
    app.state.queue = asyncio.Queue()
    task = asyncio.create_task(batcher(app.state.queue))
    yield
    task.cancel()


app = FastAPI(lifespan=lifespan)


@app.post("/route")
async def route(ticket: Ticket):
    fut = asyncio.get_running_loop().create_future()
    await app.state.queue.put((ticket.text, fut))
    return await fut
