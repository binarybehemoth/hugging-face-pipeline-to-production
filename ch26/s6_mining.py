from collections import Counter

from sentence_transformers import SentenceTransformer, util

from lantern import data

tickets = data.tickets("test")
labels = [t["label"] for t in tickets]
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2")
vecs = model.encode([t["text"] for t in tickets],
                    convert_to_tensor=True)
pairs = util.paraphrase_mining_embeddings(vecs, top_k=5)
same = [labels[i] == labels[j] for _, i, j in pairs]
print(len(pairs), "pairs;", sum(same[:200]),
      "of the top 200 agree")
for threshold in (0.7, 0.6):
    groups = util.community_detection(vecs, threshold=threshold,
                                      min_community_size=5)
    pure = [Counter(labels[k] for k in g).most_common(1)[0][1]
            / len(g) for g in groups]
    print(f"threshold {threshold}: {len(groups)} groups,",
          sum(map(len, groups)), "tickets, purity",
          round(sum(pure) / len(pure), 2))
