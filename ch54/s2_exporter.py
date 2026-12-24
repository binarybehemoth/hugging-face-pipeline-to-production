import torch
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)
from transformers.exporters import (ExportedModel, OnnxConfig,
                                    OnnxExporter)

import lantern
from ch38.router import ensure_router
from lantern import data, show

router = ensure_router()
tok = AutoTokenizer.from_pretrained(router)
model = AutoModelForSequenceClassification.from_pretrained(
    router, dtype=torch.float32).eval()
sample = tok(["where is my order LL-48213?",
              "the tent pole snapped on the first night"],
             padding=True, return_token_type_ids=False,
             return_tensors="pt")
exported = OnnxExporter().export(
    model, dict(sample), config=OnnxConfig(dynamic=True))
folder = lantern.work("ch54/exporter-onnx")
exported.save_pretrained(folder)
for f in sorted(folder.iterdir()):
    print(f"  {f.name:16} {show.size(f.stat().st_size):>7}")
onnx_model = ExportedModel.from_pretrained(folder, device="cpu")
out = onnx_model(**tok(["my stove came with a cracked burner"],
                       return_tensors="pt"))
print(type(out).__name__, out.logits.argmax(-1).item())

texts = [t["text"] for t in data.tickets("test")]
worst, same = 0.0, 0
for i in range(0, len(texts), 32):
    enc = tok(texts[i:i + 32], padding=True, truncation=True,
              max_length=128, return_tensors="pt")
    out = onnx_model(**enc)
    with torch.no_grad():
        ref = model(input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"]).logits
    worst = max(worst, (out.logits - ref).abs().max().item())
    same += (out.logits.argmax(-1) == ref.argmax(-1)).sum().item()
print(f"600 test tickets: largest logit difference {worst:.1e},"
      f" same label {same}")
