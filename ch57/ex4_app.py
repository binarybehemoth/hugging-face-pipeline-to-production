"""Exercise 4: the two apps of s6_service with ONNX Runtime (int8)."""
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

import s6_service
from ch54.export import ensure_onnx

folder = ensure_onnx()                 # quantized model included
session = ort.InferenceSession(
    str(folder / "onnx" / "model_quantized.onnx"),
    providers=["CPUExecutionProvider"])
tok = AutoTokenizer.from_pretrained(folder)
LABELS = s6_service.model.config.id2label


def classify(texts: list[str]) -> list[dict]:
    """The same contract as s6_service.classify, on ONNX Runtime."""
    enc = tok(texts, padding=True, truncation=True, max_length=128,
              return_tensors="np", return_token_type_ids=False)
    logits = session.run(["logits"], dict(enc))[0]
    e = np.exp(logits - logits.max(-1, keepdims=True))
    probs = e / e.sum(-1, keepdims=True)
    return [{"label": LABELS[int(i)], "score": round(float(p[i]), 3)}
            for p, i in zip(probs, probs.argmax(-1))]


s6_service.classify = classify         # both routes look it up
naive, batched = s6_service.naive, s6_service.batched
