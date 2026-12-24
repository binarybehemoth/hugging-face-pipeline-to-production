from sentence_transformers import CrossEncoder
from torch.nn import Sigmoid

from lantern import data

text = {p["id"]: p["text"] for p in data.passages()}
query = "My tracking number begins with BJX. Who is the carrier?"
cands = [text[i] for i in ("hb-051#7", "hb-010#2", "hb-010#4")]

ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
print(ce.num_labels, ce.max_seq_length, ce.activation_fn)
pairs = [(query, c) for c in cands]
print(ce.predict(pairs).round(3))
print(ce.predict(pairs, activation_fn=Sigmoid()).round(3))
for hit in ce.rank(query, cands, top_k=2, return_documents=True):
    print(hit["corpus_id"], round(hit["score"], 3),
          hit["text"].splitlines()[0])
