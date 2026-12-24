import time

import numpy as np
import onnxruntime as ort
import torch
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)

import lantern
from ch38.router import ensure_router
from ch54.export import ensure_onnx, quantize_onnx
from lantern import data, show

folder = ensure_onnx(quantized=False)
fp32 = folder / "onnx" / "model.onnx"
int8 = fp32.with_name("model_quantized.onnx")
with lantern.hw.Timer() as t:
    quantize_onnx(fp32, int8)
print(f"quantized in {t.seconds:.1f} s")

router = ensure_router()
tok = AutoTokenizer.from_pretrained(folder)
model = AutoModelForSequenceClassification.from_pretrained(
    router, dtype=torch.float32).eval()


def pytorch(enc):
    with torch.no_grad():
        tensors = {k: torch.from_numpy(v) for k, v in enc.items()}
        return model(**tensors).logits.numpy()


def onnx(path):
    options = ort.SessionOptions()
    options.add_session_config_entry(
        "session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(
        path, options, providers=["CPUExecutionProvider"])
    return lambda enc: session.run(["logits"], dict(enc))[0]


runs = {"PyTorch float32": (pytorch,
                            router / "model.safetensors"),
        "ONNX float32": (onnx(fp32), fp32),
        "ONNX int8": (onnx(int8), int8)}
tickets = data.tickets("test")
gold = np.array([data.LABELS.index(t["label"]) for t in tickets])
one = tok(["where is my order LL-48213? it was due friday"],
          return_token_type_ids=False, return_tensors="np")
times = {name: [] for name in runs}
for n in range(55):                    # interleaved; 5 warm up
    for name, (run, _) in runs.items():
        t0 = time.perf_counter()
        run(one)
        if n >= 5:
            times[name].append(time.perf_counter() - t0)
pred = {name: [] for name in runs}
spent = dict.fromkeys(runs, 0.0)
for i in range(0, len(tickets), 32):
    texts = [t["text"] for t in tickets[i:i + 32]]
    enc = tok(texts, padding=True, truncation=True,
              max_length=128, return_token_type_ids=False,
              return_tensors="np")
    for name, (run, _) in runs.items():
        t0 = time.perf_counter()
        pred[name] += list(run(enc).argmax(-1))
        spent[name] += time.perf_counter() - t0
rows = [[name, f"{file.stat().st_size / 1e6:.1f}",
         f"{1000 * np.median(times[name]):.1f}",
         f"{spent[name]:.1f}",
         f"{np.mean(np.array(pred[name]) == gold):.3f}"]
        for name, (run, file) in runs.items()]
show.table(rows, ["model", "MB", "ms", "600 (s)", "accuracy"],
           align="lrrrr")
