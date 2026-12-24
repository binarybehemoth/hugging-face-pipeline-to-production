import torch
from huggingface_hub import PyTorchModelHubMixin

import lantern


class HeadV1(torch.nn.Module, PyTorchModelHubMixin,
             license="apache-2.0", tags=["larch-lantern"]):
    def __init__(self, dim: int = 384, n_labels: int = 8):
        super().__init__()
        self.hidden = torch.nn.Linear(dim, 64)
        self.out = torch.nn.Linear(64, n_labels)


class HeadV2(torch.nn.Module, PyTorchModelHubMixin):
    def __init__(self, dim: int = 384, n_labels: int = 10,
                 dropout: float = 0.1):
        super().__init__()
        self.hidden = torch.nn.Linear(dim, 64)
        self.drop = torch.nn.Dropout(dropout)
        self.out = torch.nn.Linear(64, n_labels)


folder = lantern.work("ch10/ex4-head")
HeadV1().save_pretrained(folder)
print((folder / "config.json").read_text().replace("\n", ""))
print(sorted(p.name for p in folder.iterdir()))
back = HeadV2.from_pretrained(folder)
print("labels:", back.out.out_features, "dropout:", back.drop.p)
