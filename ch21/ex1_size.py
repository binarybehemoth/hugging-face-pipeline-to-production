import numpy as np
from PIL import Image
from transformers import AutoImageProcessor

from lantern import data

vit = "google/vit-base-patch16-224"
photo = Image.open(data.photos()[15]["path"])     # P-16
proc = AutoImageProcessor.from_pretrained(vit)
cfg = proc.to_dict()
size = {"height": 96, "width": 128}
pv = proc(photo, size=size, return_tensors="pt")["pixel_values"]
print(tuple(pv.shape), pv.dtype, f"{pv.min():.3f} {pv.max():.3f}")
r = np.asarray(photo.resize((128, 96), Image.BILINEAR))
s = r.astype(np.float32) * cfg["rescale_factor"]
n = (s - cfg["image_mean"]) / cfg["image_std"]
for name, a in (("resized", r), ("rescaled", s),
                ("normalized", n)):
    print(f"{name:10}", a[0, 0].round(4))
print("processor ", pv[0, :, 0, 0].numpy().round(4))
diff = np.abs(n.transpose(2, 0, 1) - pv[0].numpy()).max()
print(f"by hand: largest difference {diff:.4f}")
print("stored size unchanged:", proc.to_dict()["size"])
