"""Exercise 4: the 12 requests on the CPU only, float32 (run without the GPU)."""
import statistics
import time

import torch
from PIL import Image

import lantern
from desk import DEV, DTYPE, Desk, speakable
from lantern import data

assert DEV == "cpu" and DTYPE == torch.float32
WAV = lantern.work("ch72/ex4-reply.wav")
desk, log = Desk(), {}


def lap(step, t):
    log.setdefault(step, []).append(time.perf_counter() - t)
    return time.perf_counter()


for note, photo in zip(data.voice_notes(), data.photos()):
    t = time.perf_counter()
    text = desk.hear(note["path"])
    t = lap("hear", t)
    desk.route(text)
    t = lap("route", t)
    reply = desk.answer(text)
    t = lap("answer", t)
    desk.speak(speakable(reply), WAV)
    t = lap("speak", t)
    desk.look(Image.open(photo["path"]).convert("RGB"))
    lap("look", t)
total = 0.0
for step, secs in log.items():
    med = statistics.median(secs[1:])
    total += med
    print(f"{step:7} first {secs[0]:5.1f} s  median {med:5.2f} s")
print(f"request: about {total:.1f} s on the CPU (sum of medians)")
