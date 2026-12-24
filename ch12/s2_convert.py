import torch
from safetensors.torch import save_file
from transformers import AutoModel

import lantern

model = AutoModel.from_pretrained(
    "hf-internal-testing/tiny-random-bert")
old = lantern.work("ch12/old-checkpoint")      # 2022-style folder
model.config.save_pretrained(old)
torch.save(model.state_dict(), old / "pytorch_model.bin")

state = torch.load(old / "pytorch_model.bin", weights_only=True)
save_file(state, old / "model.safetensors",
          metadata={"format": "pt"})
(old / "pytorch_model.bin").unlink()           # keep one copy
again = AutoModel.from_pretrained(old, use_safetensors=True)
print(len(state), "tensors, identical:",
      all(torch.equal(state[k], v)
          for k, v in again.state_dict().items()))
