import shutil
import subprocess
import sys
from pathlib import Path

from transformers import PrinterCallback, Trainer, TrainerCallback

from common import args, new_model, parts

RUN = dict(save_strategy="steps", save_steps=20, logging_steps=10)


class StepPrinter(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        print("step", state.global_step, flush=True)


def trainer(name, callbacks=None, **overrides):
    t = Trainer(model=new_model(), callbacks=callbacks,
                args=args(name, **{**RUN, **overrides}), **parts)
    t.remove_callback(PrinterCallback)
    return t


if sys.argv[1:] == ["child"]:        # the run that will be killed
    trainer("resume", callbacks=[StepPrinter()]).train()
    sys.exit()

out = Path(args("resume").output_dir)
shutil.rmtree(out, ignore_errors=True)
child = subprocess.Popen([sys.executable, __file__, "child"],
                         stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True)
for line in child.stdout:
    if line.strip() == "step 30":
        child.kill()             # no clean-up, like a power cut
        break
child.wait()
left = [p.name for p in out.iterdir()]
print("killed after step 30; left on disk:", left)

resumed = trainer("resume")
resumed.train(resume_from_checkpoint=True)
log = resumed.state.log_history
print("steps logged:", [h["step"] for h in log if "loss" in h])
reference = trainer("reference", save_strategy="no")
reference.train()
for name, t in [("uninterrupted", reference),
                ("resumed", resumed)]:
    m = t.evaluate()
    print(f"{name:13}  eval_loss {m['eval_loss']:.3f}"
          f"  accuracy {m['eval_accuracy']:.3f}")
shutil.rmtree(out)                   # checkpoints of 804 MB each
