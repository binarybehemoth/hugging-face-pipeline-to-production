from sentence_transformers import SentenceTransformer

from lantern import data

titles = [doc["title"] for doc in data.handbook()]
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2")
query = model.encode(["Can I send my boots back if they pinch?"])
scores = model.similarity(query, model.encode(titles))[0]
for i in scores.argsort(descending=True)[:3].tolist():
    print(f"{scores[i]:.3f}  {titles[i]}")
