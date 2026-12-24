import time

import numpy as np
import onnxruntime as ort
import torch
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)

import lantern
from ch38.router import ensure_router
from ch54.export import ensure_onnx, export_onnx, quantize_onnx
from lantern import data, show


def pytorch(folder):
    model = AutoModelForSequenceClassification.from_pretrained(
        folder, dtype=torch.float32).eval()

    def run(enc):
        with torch.no_grad():
            tensors = {k: torch.from_numpy(v)
                       for k, v in enc.items()}
            return model(**tensors).logits.numpy()
    return run


def onnx(path):
    options = ort.SessionOptions()
    options.add_session_config_entry(
        "session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(
        path, options, providers=["CPUExecutionProvider"])
    return lambda enc: session.run(["logits"], dict(enc))[0]


student = lantern.work("ch55/student-kd")       # saved in 55.2
folder = lantern.work("ch55/student-onnx")
if not (folder / "onnx" / "model.onnx").exists():
    fp32 = export_onnx(student, folder)         # Chapter 54
    quantize_onnx(fp32, fp32.with_name("model_quantized.onnx"))
variants = {"teacher": (ensure_router(), ensure_onnx()),
            "student": (student, folder)}
runs = {}
for name, (torch_dir, onnx_dir) in variants.items():
    fp32 = onnx_dir / "onnx" / "model.onnx"
    int8 = fp32.with_name("model_quantized.onnx")
    weights = torch_dir / "model.safetensors"
    runs[f"{name} PyTorch fp32"] = (pytorch(torch_dir), weights)
    runs[f"{name} ONNX fp32"] = (onnx(fp32), fp32)
    runs[f"{name} ONNX int8"] = (onnx(int8), int8)

tok = AutoTokenizer.from_pretrained(student)    # same vocabulary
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
for i in range(0, len(tickets), 32):
    enc = tok([t["text"] for t in tickets[i:i + 32]],
              padding=True, truncation=True, max_length=128,
              return_token_type_ids=False, return_tensors="np")
    for name, (run, _) in runs.items():
        pred[name] += list(run(enc).argmax(-1))
show.table([[name, f"{file.stat().st_size / 1e6:.1f}",
             f"{1000 * np.median(times[name]):.1f}",
             f"{np.mean(np.array(pred[name]) == gold):.3f}"]
            for name, (_, file) in runs.items()],
           headers=["variant", "MB", "ms", "acc"])
