import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2")
texts = ["Where is my order?",
         "My parcel has not arrived.",
         "How do I wash a down jacket?"]
vectors = model.encode(texts)
print(type(vectors).__name__, vectors.shape, vectors.dtype)
print("lengths:", np.linalg.norm(vectors, axis=1).round(3))
print(model.similarity(vectors, vectors).numpy().round(3))
model.similarity_fn_name = "euclidean"
print("euclidean, first text against the others:",
      model.similarity(vectors[:1], vectors[1:]).numpy().round(3))
