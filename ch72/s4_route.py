import statistics
import time

from ch50.metrics import bootstrap_ci
from desk import Desk
from lantern import data, show

desk = Desk()
notes = data.voice_notes()        # 12 notes, synthetic speech
gold = [n["label"] for n in notes]
inputs = {"transcripts": [desk.hear(n["path"]) for n in notes],
          "typed tickets": [n["source_text"] for n in notes]}
for name, texts in inputs.items():
    got, secs = [], []
    for text in texts:
        t = time.perf_counter()
        got.append(desk.route(text))
        secs.append(time.perf_counter() - t)
    ci = bootstrap_ci(gold, [intent for intent, _ in got])
    print(f"{name}: accuracy {ci['value']:.3f}"
          f" (95% CI {ci['low']:.2f}-{ci['high']:.2f}),"
          f" median {1000 * statistics.median(secs):.0f} ms")
    for n, (intent, p), text in zip(notes, got, texts):
        if intent != n["label"]:
            show.say(f"  {n['id']} {n['label']} -> {intent}"
                     f" {p:.2f}: {show.cut(show.safe(text), 34)}")
