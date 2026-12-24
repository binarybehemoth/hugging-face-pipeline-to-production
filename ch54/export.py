"""Chapter 54: the ticket router exported to ONNX, and to int8."""
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)

import lantern
from ch38.router import ensure_router


def export_onnx(model_dir, out_dir) -> Path:
    """One-file ONNX graph beside the config and tokenizer."""
    out_dir = Path(out_dir)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, dtype=torch.float32).eval()
    sample = tok(["where is my order?", "my tent pole snapped"],
                 padding=True, return_token_type_ids=False,
                 return_tensors="pt")
    batch = torch.export.Dim("batch")
    seq = torch.export.Dim("seq")
    path = out_dir / "onnx" / "model.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, (), path, kwargs=dict(sample),
        input_names=list(sample), output_names=["logits"],
        dynamic_shapes={k: {0: batch, 1: seq} for k in sample},
        dynamo=True, external_data=False, verbose=False)
    tok.save_pretrained(out_dir)
    model.config.save_pretrained(out_dir)
    return path


def quantize_onnx(src, dst) -> Path:
    """Dynamic int8: weights as 8-bit integers with a scale."""
    quantize_dynamic(src, dst, weight_type=QuantType.QInt8)
    return Path(dst)


def ensure_onnx(quantized: bool = True) -> Path:
    """The exported router's folder; builds what is missing."""
    out_dir = lantern.work("ch54/ticket-router-onnx")
    fp32 = out_dir / "onnx" / "model.onnx"
    if not fp32.exists():
        print("building ch54/ticket-router-onnx: about 1 minute"
              " on the CPU")
        export_onnx(ensure_router(), out_dir)
    int8 = fp32.with_name("model_quantized.onnx")
    if quantized and not int8.exists():
        quantize_onnx(fp32, int8)
    return out_dir
