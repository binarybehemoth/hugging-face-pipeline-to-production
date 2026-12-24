import logging
import os
import warnings

import torch
from transformers import AutoModel, TrainingArguments
from transformers.utils import logging as hf_logging

TINY = "hf-internal-testing/tiny-random-bert"
seen = []


class CollectDeprecations(logging.Handler):
    def emit(self, record):
        msg = record.getMessage()
        if "deprecated" in msg:
            seen.append(("log", msg.splitlines()[0][:55]))


log = hf_logging.get_logger("transformers")
log.addHandler(CollectDeprecations())
print("TRANSFORMERS_VERBOSITY =",
      os.environ.get("TRANSFORMERS_VERBOSITY", "(not set)"),
      "| logger level", log.getEffectiveLevel())
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    AutoModel.from_pretrained(TINY, torch_dtype=torch.float32)
    TrainingArguments("out", gradient_checkpointing=True)
    try:
        TrainingArguments("out", warmup_ratio=0.1)
    except TypeError as e:
        seen.append(("error", str(e)[:55]))
seen += [("warning", str(w.message)[:55]) for w in caught
         if "deprecated" in str(w.message)]
for channel, msg in seen:
    print(f"{channel:8}{msg}")
