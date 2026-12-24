# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "onnxruntime==1.32.0",
#     "tokenizers==0.23.3",
#     "numpy",
# ]
#
# [tool.hf-jobs]
# flavor = "cpu-basic"
# timeout = "10m"
# labels = { project = "lantern" }
# ///
"""Route the day's tickets with the ONNX router (Chapter 54)."""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("--model", default="/model")    # router folder
p.add_argument("--input", default="/input/tickets.jsonl")
p.add_argument("--out", default="/out")
a = p.parse_args()

model = Path(a.model)
config = json.loads((model / "config.json").read_text())
labels = config["id2label"]
tok = Tokenizer.from_file(str(model / "tokenizer.json"))
tok.enable_truncation(128)
tok.enable_padding()
sess = ort.InferenceSession(str(model / "onnx/model_quantized.onnx"))
rows = [json.loads(line) for line in open(a.input, encoding="utf-8")]
enc = tok.encode_batch([r["text"] for r in rows])
feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
        "attention_mask": np.array([e.attention_mask for e in enc],
                                   dtype=np.int64)}
logits = sess.run(["logits"], feed)[0]
pred = [labels[str(i)] for i in logits.argmax(-1)]
report = {"tickets": len(rows),
          "counts": dict(collections.Counter(pred).most_common())}
if all("label" in r for r in rows):            # labeled test data
    hits = sum(p_ == r["label"] for p_, r in zip(pred, rows))
    report["accuracy"] = round(hits / len(rows), 3)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
with open(out / "report.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(report) + "\n")
print(json.dumps(report))
