from sentence_transformers import SentenceTransformer

from ch25.index import ensure_index, score_run, search
from lantern import data, show

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ids, matrix = ensure_index(MODEL)
model = SentenceTransformer(MODEL)
questions = data.questions()
vectors = model.encode_query([q["question"] for q in questions],
                             normalize_embeddings=True)
ranked = search(vectors, matrix, ids, k=10)
top2 = [f"{pid} {score:.3f}" for pid, score in ranked[0][:2]]
print("index:", matrix.shape, "| q01:", top2)
result = score_run(ranked, [q["passage_ids"] for q in questions])
show.say("  ".join(f"{k} {v:.3f}" for k, v in result.items()
                   if k != "n"))

title = {p["id"]: p["text"].splitlines()[0]
         for p in data.passages()}
missed = [(q, row) for q, row in zip(questions, ranked)
          if q["passage_ids"] and not any(
              pid in q["passage_ids"] for pid, _ in row[:5])]
print(len(missed), "questions miss the top 5; the first three:")
for q, row in missed[:3]:
    print(q["id"], show.cut(q["question"], 60))
    print("  gold:", show.cut(title[q["passage_ids"][0]], 56))
    print("  top: ", show.cut(title[row[0][0]], 56))
best = {True: [], False: []}
for q, row in zip(questions, ranked):
    best[bool(q["passage_ids"])].append(row[0][1])
high = max(best[False])
below = sum(s < high for s in best[True])
show.say(f"top score, 8 unanswerable: {min(best[False]):.2f} to "
         f"{high:.2f}; answerable questions below {high:.2f}: "
         f"{below} of {len(best[True])}")
