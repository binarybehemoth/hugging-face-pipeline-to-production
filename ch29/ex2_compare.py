import json

import numpy as np
from sentence_transformers import SentenceTransformer

import lantern

js = json.loads(lantern.work("ch29/ex2_js.json").read_text())
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                            device="cpu")
py = model.encode("Can I swap my boots for a bigger size?",
                  normalize_embeddings=True)
print("python first three:", np.round(py[:3], 4))
for dtype, vec in js.items():
    vec = np.array(vec, dtype=np.float32)
    print(f"{dtype:5} max |diff| {np.abs(vec - py).max():.2e}"
          f"  cosine {float(vec @ py):.6f}")
