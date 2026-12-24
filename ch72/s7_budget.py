import json
import statistics
import time
from contextlib import contextmanager

import torch
from PIL import Image

import lantern
from desk import Desk, speakable
from lantern import data, hw, show

cap = hw.cap_gpu_memory()              # raise instead of spilling
notes, photos = data.voice_notes(), data.photos()
WAV = lantern.work("ch72/budget-reply.wav")


@contextmanager
def timed(log, step):
    """Append (seconds, GPU MB allocated afterwards) to log."""
    t = time.perf_counter()
    yield
    mb = torch.cuda.memory_allocated() / 2**20
    log.setdefault(step, []).append((time.perf_counter() - t, mb))


def request(desk, note, photo, log):
    """One voice note and one photo through the five steps."""
    with timed(log, "hear"):
        text = desk.hear(note["path"])
    with timed(log, "route"):
        desk.route(text)
    with timed(log, "answer"):
        reply = desk.answer(text)
    with timed(log, "speak"):
        desk.speak(speakable(reply), WAV)
    with timed(log, "look"):
        desk.look(Image.open(photo["path"]).convert("RGB"))


resident, log = Desk(), {}
for note, photo in zip(notes, photos):  # 12 requests
    request(resident, note, photo, log)
peak = torch.cuda.max_memory_allocated() / 2**20
oom = "it fit"
try:
    resident.look(Image.open(photos[0]["path"]), split=True)
except torch.OutOfMemoryError as e:
    oom = f"{type(e).__name__} ({str(e).split('. ')[1]})"
del resident
hw.free()                         # empty the cache, reset peak
lazy, one = Desk(resident=False), {}
request(lazy, notes[0], photos[0], one)
rows = []
for step, runs in log.items():
    secs = [s for s, _ in runs]
    rows.append({"step": step, "first s": secs[0],
                 "median s": statistics.median(secs[1:]),
                 "GPU MB after": round(runs[0][1]),
                 "alone s": one[step][0][0]})
show.table(rows, floats=2)
per = [sum(runs[i][0] for runs in log.values())
       for i in range(1, len(notes))]       # requests 2 to 12
print(f"resident: request median {statistics.median(per):.1f} s,"
      f" peak {peak:,.0f} MB of a {cap:,.0f} MB cap")
print("splitting on:", oom)
alone = sum(runs[0][0] for runs in one.values())
print(f"one at a time: request {alone:.1f} s, peak"
      f" {torch.cuda.max_memory_allocated() / 2**20:,.0f} MB")
json.dump({"resident": log, "one": one, "peak": peak},
          open(lantern.work("ch72/budget.json"), "w"))
