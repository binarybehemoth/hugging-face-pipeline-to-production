import datasets
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from torchvision.transforms import v2

import lantern

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()

folder = lantern.work("ch34/photos")       # the folder of 34.2.1
train = load_dataset(str(folder), split="train")
augment = v2.Compose([v2.RandomResizedCrop(64, scale=(0.6, 1.0)),
                      v2.RandomHorizontalFlip(), v2.ToImage(),
                      v2.ToDtype(torch.float32, scale=True)])

def on_access(batch):                 # a dict of lists
    pics = batch.pop("image")
    batch["pixel_values"] = [augment(p) for p in pics]
    return batch

live = train.with_transform(on_access)
a, b = live[0]["pixel_values"], live[0]["pixel_values"]
print(live.format["type"], tuple(a.shape), a.dtype,
      "| same crop twice:", torch.equal(a, b))
lantern.hw.seed(0)
batch = next(iter(DataLoader(live, batch_size=4, shuffle=True)))
print(sorted(batch), tuple(batch["pixel_values"].shape),
      batch["label"].tolist())

frozen = train.map(lambda b: {"pixel_values": [
    augment(p).numpy() for p in b["image"]]},
    batched=True, remove_columns=["image"])
print(f"map: {frozen.data.nbytes:,} B of arrays, frozen;",
      f"paths: {train.data.nbytes:,} B")
