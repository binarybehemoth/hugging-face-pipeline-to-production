from PIL import Image
from transformers import pipeline

from lantern import data

tent = Image.open(data.photos()[0]["path"]).convert("RGB")  # P-01
seg = pipeline("image-segmentation",
               model="nvidia/segformer-b0-finetuned-ade-512-512")
regions = seg(tent)
print(len(regions), "regions | score:", regions[0]["score"],
      "| mask:", regions[0]["mask"].mode, regions[0]["mask"].size)
for r in regions:
    r["share"] = r["mask"].histogram()[255] / (512 * 512)
for r in sorted(regions, key=lambda r: -r["share"])[:3]:
    print(f"{r['label']:6} {r['share']:.1%}")
try:
    seg(tent, subtask="instance")
except ValueError as e:
    print("ValueError:", str(e).split(" for model")[0])
# by hand (quoted in 22.6.1): one channel per class at 1/4 size
import torch  # noqa: E402

inputs = seg.image_processor(tent, return_tensors="pt")
with torch.no_grad():
    print(tuple(seg.model(**inputs.to(seg.device)).logits.shape))
