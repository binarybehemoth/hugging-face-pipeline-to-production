import torch

import lantern

trapped = lantern.work("ch12/pickle") / "trapped.pt"   # s1_torch_load
torch.serialization.add_safe_globals([print])
print("allowed now:", print in torch.serialization.get_safe_globals())
state = torch.load(trapped)                 # weights_only=True still
print("keys:", list(state), "| x =", state["x"])
