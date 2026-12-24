import subprocess
import sys

from transformers import (AutoConfig,
                          AutoModelForSequenceClassification)

import lantern
from lantern import show
from s9_bow import BowConfig, BowForSequenceClassification

AutoConfig.register("lantern-bow", BowConfig)
AutoModelForSequenceClassification.register(
    BowConfig, BowForSequenceClassification)
model = BowForSequenceClassification(BowConfig(num_labels=8))
plain = lantern.work("ch14/bow")
model.save_pretrained(plain)
back = AutoModelForSequenceClassification.from_pretrained(plain)
print(type(back).__name__, f"{back.num_parameters():,}")
print(sorted(f.name for f in plain.iterdir()))

BowConfig.register_for_auto_class()
BowForSequenceClassification.register_for_auto_class(
    "AutoModelForSequenceClassification")
shared = lantern.work("ch14/bow-shared")
model.save_pretrained(shared)
print(sorted(f.name for f in shared.iterdir()))

CHILD = """import sys
from transformers import AutoModelForSequenceClassification as A
path, trust = sys.argv[1], sys.argv[2] == "yes"
try:
    m = A.from_pretrained(path, trust_remote_code=trust)
    print(type(m).__name__)
except ValueError as e:
    print(str(e).replace(path, "<folder>").split(". ")[0])"""
for folder, trust in [(plain, "no"), (shared, "no"),
                      (shared, "yes")]:
    run = subprocess.run([sys.executable, "-c", CHILD,
                          str(folder), trust],
                         capture_output=True, text=True)
    answer = run.stdout.strip()
    show.say(f"{folder.name}, trust={trust}: {answer}")
