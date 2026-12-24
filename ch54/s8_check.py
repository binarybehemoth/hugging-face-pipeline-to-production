import numpy as np
import onnxruntime as ort
import openvino as ov
import torch
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)

import lantern
from ch38.router import LABELS, ensure_router
from ch50.metrics import mcnemar
from ch54.export import ensure_onnx
from lantern import data, show

folder = ensure_onnx()
tok = AutoTokenizer.from_pretrained(folder)
model = AutoModelForSequenceClassification.from_pretrained(
    ensure_router(), dtype=torch.float32).eval()
cpu = ["CPUExecutionProvider"]
fp32 = ort.InferenceSession(folder / "onnx/model.onnx",
                            providers=cpu)
int8 = ort.InferenceSession(folder / "onnx/model_quantized.onnx",
                            providers=cpu)
vino = ov.Core().compile_model(
    lantern.work("ch54/openvino") / "fp16.xml", "CPU")
runs = {"ONNX float32": lambda enc: fp32.run(None, enc)[0],
        "OpenVINO fp16": lambda enc: vino(enc)["logits"],
        "ONNX int8": lambda enc: int8.run(None, enc)[0]}

tickets = data.tickets("test")
gold = np.array([LABELS.index(t["label"]) for t in tickets])
out = {name: [] for name in ["PyTorch", *runs]}
for i in range(0, len(tickets), 32):
    enc = dict(tok([t["text"] for t in tickets[i:i + 32]],
                   padding=True, truncation=True, max_length=128,
                   return_token_type_ids=False,
                   return_tensors="np"))
    with torch.no_grad():
        tensors = {k: torch.from_numpy(v) for k, v in enc.items()}
        out["PyTorch"].append(model(**tensors).logits.numpy())
    for name, run in runs.items():
        out[name].append(run(enc))
out = {name: np.concatenate(parts) for name, parts in out.items()}
ref = out.pop("PyTorch")
rows = [[name, f"{np.abs(o - ref).max():.1e}",
         f"{(o.argmax(1) == ref.argmax(1)).sum()}/{len(gold)}",
         f"{(o.argmax(1) == gold).mean():.4f}"]
        for name, o in out.items()]
show.table(rows, ["variant", "max diff", "same label",
                  "accuracy"], align="lrrr")

before, after = ref.argmax(1), out["ONNX int8"].argmax(1)
test = mcnemar(gold, before, after)
print(f"only float32 right: {test['a_only']}, only int8 right: "
      f"{test['b_only']}, McNemar p = {test['p']:.2f}")
for i in np.flatnonzero(before != after)[:3]:
    print(show.cut(tickets[i]["text"], 62))
    names = [LABELS[k[i]] for k in (gold, before, after)]
    print("  gold {}, float32 {}, int8 {}".format(*names))
