import torch
from transformers import (AutoModelForCausalLM,
                          AutoModelForSequenceClassification)

from lantern import hw

hw.cap_gpu_memory()                       # see 42.2
mb = lambda: f"{torch.cuda.memory_allocated() / 2**20:6,.0f} MB"
cases = [(AutoModelForSequenceClassification, 32,
          "distilbert/distilbert-base-uncased"),
         (AutoModelForCausalLM, 1,
          "HuggingFaceTB/SmolLM2-360M-Instruct")]
for cls, rows, repo in cases:
    model = cls.from_pretrained(repo).to("cuda").train()
    print(f"{repo.split('/')[1]}, {model.dtype}: weights {mb()}")
    ids = torch.randint(1000, 20000, (rows, 128), device="cuda")
    labels = ids if rows == 1 else torch.zeros_like(ids[:, 0])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    try:
        loss = model(input_ids=ids, labels=labels).loss
        print(f"  forward     {mb()}   graph kept")
        loss.backward()
        del loss                # its graph holds the weights
        print(f"  backward    {mb()}   graph freed, gradients")
        opt.step()
        print(f"  AdamW step  {mb()}   state created")
    except torch.OutOfMemoryError:
        print(f"  OutOfMemoryError with {mb()} allocated")
    del model, opt
    hw.free()
