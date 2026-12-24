"""Answer to exercise 3: the Chapter 38 router in NF4 against 16/32-bit."""
import torch
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer, BitsAndBytesConfig, pipeline)

from ch38.router import ensure_router, predict
from ch50.metrics import mcnemar, report
from lantern import data, hw

rows = data.tickets("test")
texts, gold = [r["text"] for r in rows], [r["label"] for r in rows]
base = predict(texts)                      # Chapter 38's pipeline
print(f"router as saved: accuracy {report(gold, base)['accuracy']:.4f}")

nf4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16)
hw.free()
folder = str(ensure_router())
model = AutoModelForSequenceClassification.from_pretrained(
    folder, quantization_config=nf4, device_map="auto")
print("GPU MB:", torch.cuda.memory_allocated() // 2**20,
      "| classifier:", type(model.classifier).__name__,
      "| q_lin:", type(model.distilbert.transformer.layer[0].attention.q_lin).__name__)
tok = AutoTokenizer.from_pretrained(folder)
pipe = pipeline("text-classification", model=model, tokenizer=tok)
q = [o["label"] for o in pipe(texts, batch_size=64, truncation=True)]
r = report(gold, q)
print(f"router in NF4: accuracy {r['accuracy']:.4f}, macro-F1 {r['macro_f1']:.4f}")
print("same prediction on", sum(a == b for a, b in zip(base, q)), "of", len(q))
print("McNemar:", mcnemar(gold, base, q))
