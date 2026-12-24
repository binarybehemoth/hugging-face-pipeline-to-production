import torch
from sentence_transformers import SparseEncoder

from ch25.index import score_run
from lantern import data, show

sp = SparseEncoder("ibm-granite/granite-embedding-30m-sparse",
                   model_kwargs={"dtype": torch.float32})
dim = sp.get_embedding_dimension()
q = sp.encode_query(
    "My tracking number begins with BJX. Who is the carrier?")
print(dim, q.shape, q.layout, sp.sparsity(q)["active_dims"])
pairs = sp.decode(q, top_k=8)
s = ", ".join(f"{t} {w:.2f}" for t, w in pairs)
show.say(show.safe(s.replace(chr(0x120), "_")))

text = {p["id"]: p["text"] for p in data.passages()}
qs = [q for q in data.questions() if q["passage_ids"]]
gold = [set(q["passage_ids"]) for q in qs]
ids = list(text)
for label, qd, dd in (("all", None, None), ("32/64", 32, 64)):
    docs = sp.encode_document(list(text.values()),
                              max_active_dims=dd)
    qv = sp.encode_query([q["question"] for q in qs],
                         max_active_dims=qd)
    top = sp.similarity(qv, docs).argsort(dim=1, descending=True)
    ranked = [[ids[j] for j in r[:10]] for r in top.tolist()]
    s = score_run(ranked, gold)
    active = sp.sparsity(docs)["active_dims"]
    print(f"{label}: {active:.0f} a passage,",
          f"R@1 {s['recall@1']:.3f} R@5 {s['recall@5']:.3f}",
          f"MRR@10 {s['mrr@10']:.3f}")
