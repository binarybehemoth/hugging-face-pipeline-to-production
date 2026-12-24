import torch
from transformers import (AutoConfig,
                          AutoModelForSequenceClassification,
                          AutoTokenizer)

sst = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
config = AutoConfig.from_pretrained(sst)
tok = AutoTokenizer.from_pretrained(sst)
model = AutoModelForSequenceClassification.from_pretrained(sst)
for obj in (config, tok, model):
    print(type(obj).__name__)

batch = tok("The zipper broke on the first night.",
            return_tensors="pt")
with torch.no_grad():
    probs = model(**batch).logits.softmax(dim=-1)[0]
print(config.id2label[int(probs.argmax())], f"{probs.max():.3f}")
