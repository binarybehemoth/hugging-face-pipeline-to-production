import torch
from transformers import (AutoModelForCausalLM,
                          AutoModelForSequenceClassification)

def load(label, cls, repo, **kwargs):
    model = cls.from_pretrained(repo, device_map="auto", **kwargs)
    mb = model.get_memory_footprint() / 2**20
    print(f"{label:20} {str(model.dtype):15} {mb:4.0f} MB",
          model.device)
    return model

smol = "HuggingFaceTB/SmolLM2-135M-Instruct"
sst = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
model = load("135M, no dtype", AutoModelForCausalLM, smol)
load("135M, dtype=float32", AutoModelForCausalLM, smol,
     dtype=torch.float32)
load("SST-2, no dtype", AutoModelForSequenceClassification, sst)
print("hf_device_map:", getattr(model, "hf_device_map", None))
