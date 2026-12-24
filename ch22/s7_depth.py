from PIL import Image
from transformers import pipeline

from lantern import data, plots

pots = Image.open(data.photos()[13]["path"]).convert("RGB")
mid = "depth-anything/Depth-Anything-V2-Small-hf"
result = pipeline("depth-estimation", model=mid)(pots)
d = result["predicted_depth"]               # relative, not meters
print(sorted(result), result["depth"].mode, tuple(d.shape))
spots = {"front bowl": (110, 380), "back cup": (236, 200),
         "backdrop": (256, 40)}             # (x, y) in pixels
for name, (x, y) in spots.items():
    print(f"{name:10} {d[y-15:y+15, x-15:x+15].mean():.2f}")
pair = Image.new("RGB", (1040, 512), "white")
pair.paste(pots)
pair.paste(result["depth"], (528, 0))
plots.save_image(pair, 22, "depth")
