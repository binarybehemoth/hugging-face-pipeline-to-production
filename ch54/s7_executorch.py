import torch
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)
from transformers.exporters import (ExecutorchConfig,
                                    ExecutorchExporter,
                                    ExportedModel)

from ch38.router import ensure_router

router = ensure_router()
tok = AutoTokenizer.from_pretrained(router)
model = AutoModelForSequenceClassification.from_pretrained(
    router, dtype=torch.float32).eval()
sample = dict(tok(["where is my order?", "my tent pole snapped"],
                  padding=True, return_token_type_ids=False,
                  return_tensors="pt"))
config = ExecutorchConfig(backend="xnnpack", dynamic=True)
exported = ExecutorchExporter().export(model, sample, config)
exported.save_pretrained("router-executorch")    # model.pte
pte_model = ExportedModel.from_pretrained("router-executorch")
print(pte_model(**sample).logits.argmax(-1))
