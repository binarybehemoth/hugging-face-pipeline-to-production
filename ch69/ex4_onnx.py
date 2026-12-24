"""Exercise 4: both models of the reader as int8 ONNX files.

export_ner() exports Chapter 40's entity model with its own Auto
class and quantizes it; onnx_extract() replaces ch40.entities.extract
(same dicts, "simple" grouping of B-/I- tags); int8_router() is the
router of s6_export.py. app is service.py's app with both swapped in.
"""
import numpy as np
import onnxruntime as ort
import torch
from transformers import (AutoConfig, AutoModelForTokenClassification,
                          AutoTokenizer)

import lantern
import ch69.reader as reader
from ch40.entities import TAGS, ensure_ner
from ch54.export import ensure_onnx, quantize_onnx


def export_ner():
    out = lantern.work("ch69/entity-onnx")
    int8 = out / "onnx" / "model_quantized.onnx"
    if int8.exists():
        return int8
    tok = AutoTokenizer.from_pretrained(ensure_ner())
    model = AutoModelForTokenClassification.from_pretrained(
        ensure_ner(), dtype=torch.float32).eval()
    sample = tok(["Order LL-48213 is late", "my Ridge 2 tent broke"],
                 padding=True, return_token_type_ids=False,
                 return_tensors="pt")
    batch, seq = torch.export.Dim("batch"), torch.export.Dim("seq")
    path = out / "onnx" / "model.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, (), path, kwargs=dict(sample),
                      input_names=list(sample), output_names=["logits"],
                      dynamic_shapes={k: {0: batch, 1: seq}
                                      for k in sample},
                      dynamo=True, external_data=False, verbose=False)
    tok.save_pretrained(out)
    quantize_onnx(path, int8)
    return int8


def _session(path):
    opts = ort.SessionOptions()
    opts.add_session_config_entry("session.intra_op.allow_spinning",
                                  "0")
    return ort.InferenceSession(str(path), opts,
                                providers=["CPUExecutionProvider"])


def _softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


NER_TOK = AutoTokenizer.from_pretrained(ensure_ner())
NER = _session(export_ner())
FOLDER = ensure_onnx()
ROUTER_TOK = AutoTokenizer.from_pretrained(FOLDER)
ROUTER = _session(FOLDER / "onnx" / "model_quantized.onnx")
LABELS = AutoConfig.from_pretrained(FOLDER).id2label


def onnx_extract(texts, batch_size=32):
    texts, out = list(texts), []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        enc = NER_TOK(chunk, padding=True, truncation=True,
                      max_length=128, return_offsets_mapping=True,
                      return_token_type_ids=False, return_tensors="np")
        offsets = enc.pop("offset_mapping")
        probs = _softmax(NER.run(["logits"], dict(enc))[0])
        for text, pr, offs in zip(chunk, probs, offsets):
            ents, cur = [], None
            for p, (a, b) in zip(pr, offs):
                tag = TAGS[int(p.argmax())]
                if a == b or tag == "O":          # special, pad, O
                    cur = None
                    continue
                kind = tag[2:]
                if cur and cur["type"] == kind and tag.startswith("I-"):
                    cur["end"], cur["s"] = int(b), cur["s"] + [p.max()]
                    continue
                cur = {"type": kind, "start": int(a), "end": int(b),
                       "s": [p.max()]}
                ents.append(cur)
            out.append([{"type": e["type"],
                         "text": text[e["start"]:e["end"]],
                         "start": e["start"], "end": e["end"],
                         "score": float(np.mean(e["s"]))}
                        for e in ents])
    return out


def int8_router(texts, batch_size=32):
    out = []
    for i in range(0, len(texts), batch_size):
        enc = ROUTER_TOK(texts[i:i + batch_size], padding=True,
                         truncation=True, max_length=128,
                         return_token_type_ids=False,
                         return_tensors="np")
        p = _softmax(ROUTER.run(["logits"], dict(enc))[0])
        out += [(LABELS[int(j)], float(row[j]))
                for row, j in zip(p, p.argmax(-1))]
    return out


def read_int8(texts, **kw):
    """read_tickets with both int8 models."""
    reader.extract = onnx_extract          # what read_tickets calls
    return reader.read_tickets(texts, router=int8_router, **kw)
