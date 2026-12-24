import json
import subprocess
import sys

import lantern
from ex4_bow import BowConfig, BowForSequenceClassification

BowConfig.register_for_auto_class()
BowForSequenceClassification.register_for_auto_class(
    "AutoModelForSequenceClassification")
model = BowForSequenceClassification(BowConfig(num_labels=8))
folder = lantern.work("ch14/bow-dropout")
model.save_pretrained(folder)
config = json.loads((folder / "config.json").read_text())
print("files:", sorted(f.name for f in folder.iterdir()))
print("config.json dropout:", config["dropout"])
CHILD = """import sys
from transformers import AutoModelForSequenceClassification as A
m = A.from_pretrained(sys.argv[1], trust_remote_code=True)
print(type(m).__name__, m.config.dropout, m.drop)"""
run = subprocess.run([sys.executable, "-c", CHILD, str(folder)],
                     capture_output=True, text=True)
print("fresh process:", run.stdout.strip())
