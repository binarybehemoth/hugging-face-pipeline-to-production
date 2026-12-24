import logging
import warnings

import torch
from transformers import AutoModel, TrainingArguments
from transformers.utils import logging as hf_logging

from lantern import show

TINY = "hf-internal-testing/tiny-random-bert"


class FailOnDeprecation(logging.Handler):
    def emit(self, record):
        msg = record.getMessage()
        assert "deprecated" not in msg, msg


warnings.simplefilter("error")          # as python -W error does
log = hf_logging.get_logger("transformers")
log.addHandler(FailOnDeprecation())
calls = {
    "torch_dtype": lambda: AutoModel.from_pretrained(
        TINY, torch_dtype=torch.float32),
    "gradient_checkpointing": lambda: TrainingArguments(
        "out", gradient_checkpointing=True),
    "warmup_ratio": lambda: TrainingArguments(
        "out", warmup_ratio=0.1),
}
for name, call in calls.items():
    try:
        call()
        print(f"{name:23}passed")
    except Exception as e:
        print(f"{name:23}{type(e).__name__}")
        print("   ", show.cut(str(e).splitlines()[0], 60))
