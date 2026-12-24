from transformers import (AutoModel, AutoModelForCausalLM,
                          AutoModelForSequenceClassification)

repo = "hf-internal-testing/tiny-random-LlamaForCausalLM"
for cls in (AutoModel, AutoModelForCausalLM,
            AutoModelForSequenceClassification):
    model = cls.from_pretrained(repo)
    print(f"{type(model).__name__:30}",
          f"{model.num_parameters():>9,}")

try:
    AutoModelForCausalLM.from_pretrained(
        "hf-internal-testing/tiny-random-vit")
except ValueError as e:
    print(str(e).splitlines()[0])

import logging
import re
from logging.handlers import BufferingHandler

from lantern import show

keep = BufferingHandler(capacity=50)
logging.getLogger("transformers").addHandler(keep)
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert/distilbert-base-uncased", num_labels=8)
report = keep.buffer[-1].getMessage()
report = re.sub(r"\x1b\[[0-9;]*m", "", report)
for line in report.splitlines():
    show.say(line.rstrip().replace("\t", " "))
