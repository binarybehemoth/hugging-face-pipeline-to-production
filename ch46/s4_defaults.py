import dataclasses

from transformers import TrainingArguments
from trl import SFTConfig

from lantern import show

ta = {f.name: f.default
      for f in dataclasses.fields(TrainingArguments)}
sft = {f.name: f.default for f in dataclasses.fields(SFTConfig)}
for name, new in sft.items():
    old = ta.get(name, "absent")
    if old != "absent" and repr(old) != repr(new):
        print(f"{name:14} Trainer {old!r:6} SFTConfig {new!r}")
own = [name for name in sft if name not in ta]
print(len(own), "fields of its own, from", own[0], "to", own[-1])

try:                                  # this process has no GPU
    SFTConfig(output_dir="out")
except ValueError as e:
    show.say(f"{type(e).__name__}: {e}")
args = SFTConfig(output_dir="out", use_cpu=True)
print("resolved: bf16 =", args.bf16, "| activation_checkpointing",
      "=", args.activation_checkpointing)
