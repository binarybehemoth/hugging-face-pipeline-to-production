import logging
import re
from logging.handlers import BufferingHandler

from transformers import AutoModelForSequenceClassification

sst = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
keep = BufferingHandler(capacity=50)
logging.getLogger("transformers").addHandler(keep)
try:
    AutoModelForSequenceClassification.from_pretrained(sst, num_labels=3)
except RuntimeError as e:
    print("RuntimeError:", str(e)[:70])
model = AutoModelForSequenceClassification.from_pretrained(
    sst, num_labels=3, ignore_mismatched_sizes=True)
for record in keep.buffer:
    text = re.sub(r"\x1b\[[0-9;]*m", "", record.getMessage())
    if "MISMATCH" in text:
        print(text.split("Notes")[0].strip())
        break
print("classifier:", model.classifier)
