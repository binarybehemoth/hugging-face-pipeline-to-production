import torch
from transformers import AutoModel

import lantern
from ch38.router import ensure_router

SAFE = dict(local_files_only=True, use_safetensors=True,
            trust_remote_code=False)
old = lantern.work("ch65/pickle-only")   # a 2022-style folder
tiny = AutoModel.from_pretrained(
    "hf-internal-testing/tiny-random-bert")
tiny.config.save_pretrained(old)
torch.save(tiny.state_dict(), old / "pytorch_model.bin")

for source in (ensure_router(), "Qwen/Qwen3-1.7B", old):
    try:
        model = AutoModel.from_pretrained(source, **SAFE)
        print("loaded", type(model).__name__)
    except OSError as e:
        print(type(e).__name__, str(e).splitlines()[0][:56])
