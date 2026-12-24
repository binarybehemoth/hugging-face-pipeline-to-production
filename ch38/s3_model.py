from transformers import (AutoModelForSequenceClassification,
                          set_seed)

from ch38.router import LABELS, MODEL_ID
from lantern import show

set_seed(0)
model, info = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID, num_labels=len(LABELS),
    id2label=dict(enumerate(LABELS)),
    label2id={name: i for i, name in enumerate(LABELS)},
    output_loading_info=True)
for kind in ("unexpected_keys", "missing_keys"):
    show.say(f"{kind}: " + ", ".join(sorted(info[kind])))
new = sum(p.numel() for name, p in model.named_parameters()
          if "classifier" in name)
print(f"new: {new:,} of {model.num_parameters():,} parameters")
