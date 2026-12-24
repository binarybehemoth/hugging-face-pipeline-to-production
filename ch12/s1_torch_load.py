import torch

import lantern


class Surprise:
    def __reduce__(self):
        return (print, ("printed by the file",))


folder = lantern.work("ch12/pickle")
state = {"w": torch.ones(2, 3), "b": torch.zeros(2)}
torch.save(state, folder / "plain.pt")
torch.save({**state, "x": Surprise()}, folder / "trapped.pt")
print("plain.pt:", list(torch.load(folder / "plain.pt")))
try:
    torch.load(folder / "trapped.pt")       # weights_only=True
except Exception as e:
    msg = str(e)[str(e).find("Unsupported"):]
    print(type(e).__name__ + ":", msg[:32])
print(torch.serialization.get_unsafe_globals_in_checkpoint(
    folder / "trapped.pt"))
torch.load(folder / "trapped.pt", weights_only=False)
