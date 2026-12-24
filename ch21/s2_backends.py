import time

from PIL import Image
from transformers import AutoImageProcessor

from lantern import data, hw

photos = [Image.open(p["path"]) for p in data.photos()]
ref = None
for backend, device in (("torchvision", "cpu"), ("pil", "cpu"),
                        ("torchvision", hw.device())):
    proc = AutoImageProcessor.from_pretrained(
        "google/vit-base-patch16-224", backend=backend)
    proc(photos, return_tensors="pt", device=device)   # warm-up
    t = time.perf_counter()
    pv = proc(photos, return_tensors="pt", device=device)
    pv = pv["pixel_values"].cpu()          # waits for the GPU
    ms = (time.perf_counter() - t) * 1000
    ref = pv if ref is None else ref
    diff = (pv - ref).abs().max()
    name = type(proc).__name__
    print(f"{name:21} {device:5} {ms:4.0f} ms, diff {diff:.4f}")
