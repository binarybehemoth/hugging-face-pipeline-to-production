import statistics
import time

import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)

import lantern
from lantern import data, show

router = lantern.work("ch05/router")
out = lantern.work("ch05/onnx")
tok = AutoTokenizer.from_pretrained(router)
model = AutoModelForSequenceClassification.from_pretrained(router)
enc = tok(["a first ticket", "and a second, longer ticket"],
          padding=True, return_tensors="pt")
batch = torch.export.Dim("batch")
tokens = torch.export.Dim("tokens")
fp32, int8 = out / "router.onnx", out / "router.int8.onnx"
torch.onnx.export(
    model, (enc["input_ids"], enc["attention_mask"]), fp32,
    input_names=["input_ids", "attention_mask"],
    output_names=["logits"], dynamo=True, verbose=False,
    dynamic_shapes={"input_ids": {0: batch, 1: tokens},
                    "attention_mask": {0: batch, 1: tokens}})
quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8)

def torch_logits(text):
    with torch.inference_mode():
        enc = tok(text, return_tensors="pt")
        return model(**enc).logits.numpy()

def onnx_logits(path):
    sess = ort.InferenceSession(
        path, providers=["CPUExecutionProvider"])
    def predict(text):
        enc = tok(text, return_tensors="np")
        feeds = {"input_ids": enc["input_ids"],
                 "attention_mask": enc["attention_mask"]}
        return sess.run(["logits"], feeds)[0]
    return predict

def size(*files):
    return sum(f.stat().st_size for f in files) / 1e6

test, rows, first = data.tickets("test")[:200], [], None
for name, predict, mb in [
        ("PyTorch float32", torch_logits,
         size(router / "model.safetensors")),
        ("ONNX float32", onnx_logits(fp32),
         size(fp32, out / "router.onnx.data")),
        ("ONNX int8", onnx_logits(int8), size(int8))]:
    preds, ms = [], []
    for r in test:
        t = time.perf_counter()
        best = int(predict(r["text"]).argmax())
        ms.append((time.perf_counter() - t) * 1000)
        preds.append(model.config.id2label[best])
    first = first or preds
    hits = sum(p == r["label"] for p, r in zip(preds, test))
    same = sum(a == b for a, b in zip(preds, first))
    rows.append([name, f"{mb:.1f}",
                 f"{statistics.median(ms):.1f}",
                 f"{hits / 200:.3f}", f"{same}/200"])
show.table(rows, align="lrrrr",
           headers=["model", "MB", "ms", "accuracy", "same"])
