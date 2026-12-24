import datasets
import torch
from datasets import load_dataset
from torchvision.transforms import v2

import lantern

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()

folder = lantern.work("ch34/photos")       # the folder of 34.2.1
val = load_dataset(str(folder), split="train")
fixed = v2.Compose([v2.Resize((64, 64)), v2.ToImage(),
                    v2.ToDtype(torch.float32, scale=True)])

def on_access(batch):
    batch["pixel_values"] = [fixed(p) for p in batch.pop("image")]
    return batch

view = val.with_transform(on_access)
a, b = view[0]["pixel_values"], view[0]["pixel_values"]
print(tuple(a.shape), "| same twice:", torch.equal(a, b))
