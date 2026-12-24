import datasets
from datasets import (ClassLabel, Dataset, Features, Image, List,
                      Value)
from datasets.table import embed_table_storage
from PIL import Image as PILImage
from PIL import ImageDraw

import lantern
from lantern import data

datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()

photos = {p["id"]: p for p in data.photos()}
CATS = sorted({p["category"] for p in photos.values()})
BOXES = {"P-05": [60, 62, 452, 418], "P-07": [122, 68, 272, 374]}
features = Features({
    "image": Image(), "caption": Value("string"), "mask": Image(),
    "objects": List({"bbox": List(Value("float32"), length=4),
                     "category": ClassLabel(names=CATS)})})
rows = []
for pid, (x, y, w, h) in BOXES.items():      # x, y, w, h by hand
    p = photos[pid]
    mask = PILImage.new("L", (512, 512), 0)  # 0: background
    cid = CATS.index(p["category"]) + 1
    ImageDraw.Draw(mask).rectangle((x, y, x + w, y + h), fill=cid)
    obj = {"bbox": [x, y, w, h], "category": p["category"]}
    rows.append({"image": str(p["path"]), "caption": p["caption"],
                 "mask": mask, "objects": [obj]})
ds = Dataset.from_list(rows, features=features)
print(ds[1]["objects"], [v for _, v in ds[1]["mask"].getcolors()])

out = lantern.work("ch34/annotated")
ds.to_parquet(str(out / "paths.parquet"))
embedded = ds.with_format("arrow").map(embed_table_storage,
                                        batched=True)
embedded.to_parquet(str(out / "embedded.parquet"))
files = sorted(out.glob("*.parquet"))
print({f.name: f"{f.stat().st_size:,} B" for f in files})
