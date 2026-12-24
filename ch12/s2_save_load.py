import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

import lantern

path = lantern.work("ch12/st") / "tiny.safetensors"
state = {"w": torch.arange(6.0).view(3, 2), "b": torch.zeros(2)}
save_file(state, path, metadata={"format": "pt", "shop": "L&L"})
print(path.name, path.stat().st_size, "bytes")
back = load_file(path)                       # every tensor
print("load_file:", {k: tuple(v.shape) for k, v in back.items()})
with safe_open(path, framework="pt") as f:   # lazy: header only
    print("keys:", f.keys(), sorted(f.metadata().items()))
    print("row 1 of w:", f.get_slice("w")[1:2].tolist())
