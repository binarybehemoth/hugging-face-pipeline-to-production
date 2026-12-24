import time

import torch
from sentence_transformers import SentenceTransformer

from lantern import data

texts = [p["text"] for p in data.passages()]
runs = [("cpu", torch.float32, 8), ("cpu", torch.float32, 64)]
if torch.cuda.is_available():
    runs += [("cuda", torch.float32, 8),
             ("cuda", torch.float32, 64),
             ("cuda", torch.bfloat16, 64)]
first = None
for device, dtype, batch_size in runs:
    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2", device=device,
        model_kwargs={"dtype": dtype})
    model.encode(texts[:16])  # warm-up
    start = time.perf_counter()
    vectors = model.encode(texts, batch_size=batch_size,
                           convert_to_tensor=True).float().cpu()
    seconds = time.perf_counter() - start
    first = vectors if first is None else first
    cos = torch.cosine_similarity(vectors, first).min()
    print(f"{device:4} {str(dtype)[6:]:8} batch {batch_size:<2}"
          f" {seconds:5.1f} s   lowest cosine to CPU: {cos:.4f}")
