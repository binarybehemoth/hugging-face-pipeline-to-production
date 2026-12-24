import os
import shutil

import lantern

WORK = lantern.work("ch49/trackers")
shutil.rmtree(WORK, ignore_errors=True)    # start from nothing
os.environ["TRACKIO_DIR"] = str(WORK / "trackio")  # at import

import trackio
from common import run

for name, lr in [("lr-5e-5", 5e-5), ("lr-1e-4", 1e-4)]:
    os.environ["TENSORBOARD_LOGGING_DIR"] = str(WORK / name)
    losses, t = run(name, learning_rate=lr, project="ch49-router",
                    report_to=["trackio", "tensorboard"])
    acc = t.state.log_history[-2]["eval_accuracy"]
    print(f"{name}  loss {losses[0]:.3f} -> {losses[-1]:.3f}"
          f"  accuracy {acc:.3f}")
for r in trackio.Api().runs("ch49-router"):
    print(r.name, len(r.config), "config keys, lr",
          r.config["learning_rate"])
print("trackio:", sorted(p.name for p in WORK.glob("trackio/*")))

from tensorboard.backend.event_processing import event_accumulator

tb = event_accumulator.EventAccumulator(str(WORK / "lr-5e-5"))
tb.Reload()                                 # parse the event file
lantern.show.say("scalars: " + ", ".join(tb.Tags()["scalars"]))
loss = tb.Scalars("train/loss")
first = [(e.step, round(e.value, 3)) for e in loss[:3]]
print("train/loss:", first, "...", len(loss), "points")
