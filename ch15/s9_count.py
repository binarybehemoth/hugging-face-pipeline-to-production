import torch
from transformers import (AutoModelForSequenceClassification,
                          AutoTokenizer)

import lantern

docs = lantern.data.handbook()
smol = AutoTokenizer.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M-Instruct")
n = sorted(len(smol(d["text"])["input_ids"]) for d in docs)
words = sum(d["words"] for d in docs)
print(f"SmolLM2: {n[0]} / {n[30]} / {n[-1]} tokens a document")
print(f"{sum(n):,} in all, {sum(n) / words:.2f} per word")

SST = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
bert = AutoTokenizer.from_pretrained(SST)
enc = bert([d["text"] for d in docs])         # no truncation
m = [len(ids) for ids in enc["input_ids"]]
print(f"BERT: longest {max(m)} tokens;",
      sum(x > bert.model_max_length for x in m), "of 60 over 512")
model = AutoModelForSequenceClassification.from_pretrained(SST)
longest = enc["input_ids"][m.index(max(m))]
try:
    model(input_ids=torch.tensor([longest]))
except RuntimeError as e:
    print("RuntimeError:", str(e)[:52])
