import torch
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)

sst = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
tok = AutoTokenizer.from_pretrained(sst)
model = AutoModelForSequenceClassification.from_pretrained(sst)
batch = tok(["The zipper broke on the first night.",
             "Great boots, warm and dry."],
            padding=True, return_tensors="pt")
with torch.no_grad():
    out = model(**batch, output_hidden_states=True,
                output_attentions=True)
print(type(out).__name__, "loss", out.loss)
print(list(out.keys()))
print(len(out.hidden_states), tuple(out.hidden_states[-1].shape),
      "| attentions", out.attentions)

model.set_attn_implementation("eager")
with torch.no_grad():
    out = model(**batch, output_attentions=True)
print(len(out.attentions), tuple(out.attentions[0].shape))
