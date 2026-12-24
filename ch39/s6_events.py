import shutil
from collections import Counter
from functools import partial

from transformers import PrinterCallback, Trainer, TrainerCallback

from common import args, new_model, parts
from lantern import show


class EventCounter(TrainerCallback):
    """Counts the Trainer's events, in first-call order."""
    def __init__(self):
        self.calls = Counter()
        for name in vars(TrainerCallback):   # the 16 on_* methods
            if name.startswith("on_"):
                setattr(self, name, partial(self.count, name))

    def count(self, name, args, state, control, **kwargs):
        self.calls[name] += 1


counter = EventCounter()
trainer = Trainer(model=new_model(), callbacks=[counter], **parts,
                  args=args("events", epochs=1,
                            gradient_accumulation_steps=2,
                            eval_strategy="epoch",
                            save_strategy="epoch"))
trainer.remove_callback(PrinterCallback)
trainer.train()
show.say(", ".join(f"{name[3:]}={n}"
                   for name, n in counter.calls.items()))
summary = trainer.state.log_history[-1]
print(f"train_loss {summary['train_loss']:.2f}")
shutil.rmtree(trainer.args.output_dir)     # the 804 MB checkpoint
