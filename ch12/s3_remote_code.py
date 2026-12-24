import json
import os
import shutil
from pathlib import Path

import lantern

modules = lantern.work("ch12/modules")
os.environ["HF_MODULES_CACHE"] = str(modules)  # before the imports

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import AutoModel  # noqa: E402

repo = lantern.work("ch12/tiny-custom")         # a stand-in repo
shutil.copy(Path(__file__).with_name("modeling_tiny.py"), repo)
auto = {"AutoConfig": "modeling_tiny.TinyConfig",
        "AutoModel": "modeling_tiny.TinyModel"}
(repo / "config.json").write_text(json.dumps(
    {"model_type": "tiny-custom", "auto_map": auto}))
weights = {"proj.weight": torch.eye(4), "proj.bias": torch.zeros(4)}
save_file(weights, repo / "model.safetensors")

try:
    AutoModel.from_pretrained(repo)         # the switch is off
except ValueError as e:
    msg = str(e)
    msg = msg[msg.find(" contains"):msg.find(" You")]
    lantern.show.say("ValueError: ..." + msg)
model = AutoModel.from_pretrained(repo, trust_remote_code=True)
print("loaded:", type(model).__name__)
for p in modules.rglob("modeling_tiny.py"):
    print("copy:", p.relative_to(modules).parent.as_posix())
