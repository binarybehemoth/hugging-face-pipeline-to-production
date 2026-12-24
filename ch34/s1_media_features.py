import datasets
from datasets import Image, load_dataset


datasets.logging.set_verbosity_error()
datasets.disable_progress_bars()

beans = load_dataset("AI-Lab-Makerere/beans", split="train")
print(beans.features["image"],
      beans.data.schema.field("image").type)
row = beans[0]                      # decodes this one picture
img = row["image"]
print(type(img).__name__, img.size, img.mode,
      beans.features["labels"].int2str(row["labels"]))
raw = beans.cast_column("image", Image(decode=False))
cell = raw[0]["image"]
print("stored:", cell["path"], f"{len(cell['bytes']):,} bytes")
pics = beans["image"][:100]         # a slice decodes them all
mb = sum(p.width * p.height * 3 for p in pics) / 2**20
print(f"100 decoded: {mb:.0f} MB of pixels;",
      f"all {len(beans):,} stored: {beans.data.nbytes >> 20} MB")
