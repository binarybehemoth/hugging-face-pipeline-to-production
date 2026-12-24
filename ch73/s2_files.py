import json

import onnxruntime as ort
from transformers import AutoTokenizer

import lantern
from ch50.metrics import bootstrap_ci
from ch54.export import ensure_onnx
from ch73.page import MODEL, REPO, ensure_static_space

src = ensure_onnx()                        # Chapter 54's export
for name in MODEL:
    size = (src / name).stat().st_size
    print(f"{name:26} {size:>11,} bytes")
session = ort.InferenceSession(src / "onnx/model_quantized.onnx")
for arg in session.get_inputs() + session.get_outputs():
    print(f"{arg.name:15} {str(arg.shape):17} {arg.type}")
labels = json.loads((src / "config.json").read_text())["id2label"]
pairs = [f"{k}={v}" for k, v in labels.items()]
print("  ".join(pairs[:4]) + "\n" + "  ".join(pairs[4:]))

site = ensure_static_space()               # copies them, and more
print("site:", sorted(p.name for p in site.iterdir()))

# The same int8 file in Python, for 73.4: batches of 1 and of 32
tok = AutoTokenizer.from_pretrained(src)
tickets = lantern.data.tickets("test")
texts = [t["text"] for t in tickets]
gold = [t["label"] for t in tickets]
preds = {}
for size in (1, 32):
    preds[size] = []
    for i in range(0, len(texts), size):
        enc = tok(texts[i:i + size], padding=True,
                  return_token_type_ids=False, return_tensors="np")
        logits = session.run(["logits"], dict(enc))[0]
        preds[size] += [labels[str(j)] for j in logits.argmax(-1)]
    ci = bootstrap_ci(gold, preds[size])
    print(f"Python, batch {size}: accuracy {ci['value']:.4f}"
          f" (95% CI {ci['low']:.3f}-{ci['high']:.3f})")
lantern.work("ch73/python_int8.json").write_text(json.dumps(preds))
