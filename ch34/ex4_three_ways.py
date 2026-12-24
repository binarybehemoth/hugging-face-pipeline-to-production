import numpy as np
from datasets import Array3D, Dataset, Features, Image
from PIL import Image as PILImage

from lantern import data

path = data.photos()[0]["path"]
pixels = np.asarray(PILImage.open(path), dtype=np.float32) / 255
as_path = Dataset.from_dict({"image": [str(path)]},
                            features=Features({"image": Image()}))
as_bytes = Dataset.from_dict({"image": [{"bytes": path.read_bytes(),
                                         "path": None}]},
                             features=Features({"image": Image()}))
as_array = Dataset.from_dict(
    {"pixels": [pixels]},
    features=Features({"pixels": Array3D((512, 512, 3), "float32")}))
for name, ds in (("path", as_path), ("bytes", as_bytes),
                 ("array", as_array)):
    print(f"{name:6} {ds.data.nbytes:>10,} B")
