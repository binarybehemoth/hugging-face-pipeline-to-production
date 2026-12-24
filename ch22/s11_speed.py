import torch
from PIL import Image
from transformers import (AutoImageProcessor, AutoModel,
                          AutoModelForDepthEstimation,
                          AutoModelForImageClassification,
                          AutoModelForObjectDetection,
                          AutoModelForSemanticSegmentation)

from lantern import data, hw, show

photos = [Image.open(p["path"]).convert("RGB")
          for p in data.photos()]           # 24 generated photos
MODELS = {
    "ViT-Base": ("google/vit-base-patch16-224",
                 AutoModelForImageClassification),
    "MobileNetV4": ("timm/mobilenetv4_conv_small.e2400_r224_in1k",
                    AutoModelForImageClassification),
    "DINOv2-small": ("facebook/dinov2-small", AutoModel),
    "D-FINE nano": ("ustc-community/dfine-nano-coco",
                    AutoModelForObjectDetection),
    "SegFormer-B0": ("nvidia/segformer-b0-finetuned-ade-512-512",
                     AutoModelForSemanticSegmentation),
    "DepthAnything": ("depth-anything/Depth-Anything-V2-Small-hf",
                      AutoModelForDepthEstimation)}


def per_second(model, x, runs=3):           # images per second
    with torch.no_grad():
        model(pixel_values=x)               # warm-up
        with hw.Timer() as t:
            for _ in range(runs):
                model(pixel_values=x)
            if x.is_cuda:
                torch.cuda.synchronize()    # wait for the GPU
    return runs * len(x) / t.seconds


dev, rows = hw.device(), []
for name, (mid, auto_class) in MODELS.items():
    proc = AutoImageProcessor.from_pretrained(mid)
    with hw.Timer() as prep:
        x = proc(photos, return_tensors="pt")["pixel_values"]
    model = auto_class.from_pretrained(mid)
    cpu = per_second(model, x[:8], runs=1)
    with hw.peak() as p:
        gpu = per_second(model.to(dev), x.to(dev))   # batch of 24
    hw.free()                               # empty the GPU cache
    gpu4 = per_second(model, x[:4].to(dev))          # batch of 4
    rows.append({"model": name, "prep/s": 24 / prep.seconds,
                 "CPU/s": cpu, "GPU/s": gpu, "GPU MB": p.gpu_mb,
                 "b4/s": gpu4})
show.table(rows, floats=0)
