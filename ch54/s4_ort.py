import onnxruntime as ort
from transformers import AutoConfig, AutoTokenizer

import lantern
from ch38.router import ensure_router
from ch54.export import export_onnx

out = lantern.work("ch54/ticket-router-onnx")
path = export_onnx(ensure_router(), out)
print("providers:", ort.get_available_providers())
session = ort.InferenceSession(
    path, providers=["CPUExecutionProvider"])
for x in session.get_inputs() + session.get_outputs():
    print(f"  {x.name:15} {str(x.shape):18} {x.type}")
enc = AutoTokenizer.from_pretrained(out)(
    ["the zipper on my new tent broke on day one"],
    return_token_type_ids=False, return_tensors="np")
(logits,) = session.run(["logits"], dict(enc))
config = AutoConfig.from_pretrained(out)
print("logits", logits.shape, "->",
      config.id2label[int(logits.argmax())])
