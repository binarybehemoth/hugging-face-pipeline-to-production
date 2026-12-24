import time

import numpy as np
import onnxruntime as ort
from transformers import AutoConfig, AutoTokenizer

from ch54.export import ensure_onnx
from ch69.reader import link, pt_router, read_tickets
from lantern import data, show

folder = ensure_onnx()               # exports and quantizes once
for f in sorted(folder.rglob("*.*")):
    print(f"{f.relative_to(folder).as_posix():26}"
          f" {show.size(f.stat().st_size):>8}")

tok = AutoTokenizer.from_pretrained(folder)
labels = AutoConfig.from_pretrained(folder).id2label
opts = ort.SessionOptions()
opts.add_session_config_entry("session.intra_op.allow_spinning",
                              "0")    # no busy-waiting threads
session = ort.InferenceSession(
    folder / "onnx" / "model_quantized.onnx", opts,
    providers=["CPUExecutionProvider"])

def int8_router(texts, batch_size=32):
    """(intent, probability) per text from the int8 ONNX file."""
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], padding=True,
                  truncation=True, max_length=128,
                  return_token_type_ids=False,
                  return_tensors="np")
        logits = session.run(["logits"], dict(enc))[0]
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)                 # softmax
        out += [(labels[int(j)], float(row[j]))
                for row, j in zip(p, p.argmax(-1))]
    return out

routers = {"PyTorch": pt_router, "int8": int8_router}
ms = {name: ([], []) for name in routers}   # router, whole reader
texts = [t["text"] for t in data.tickets("test")[:100]]
for router in routers.values():
    read_tickets(texts[:5], router=router)       # load, warm up
for text in texts:                 # interleaved: same conditions
    for name, router in routers.items():
        link.cache_clear()             # every lookup paid in full
        t0 = time.perf_counter()
        router([text], 1)
        t1 = time.perf_counter()
        read_tickets([text], router=router)
        t2 = time.perf_counter()
        ms[name][0].append(1000 * (t1 - t0))
        ms[name][1].append(1000 * (t2 - t1))
for name, (alone, whole) in ms.items():
    print(f"{name:7} router {np.median(alone):.1f} ms, whole"
          f" reader {np.median(whole):.1f} ms (median of 100)")
