"""Exercise 2: round-trip synthetic questions plus the hand-written
pairs; does the filter still hurt once hand-written pairs are in?"""
import json

from datasets import Dataset, concatenate_datasets
from sentence_transformers import SentenceTransformer

import lantern
from ch25.index import score_run, search
from ch48.retriever import corpus, fit, train_pairs
from ch50.metrics import bootstrap_ci
from lantern import data, hw

rows = [json.loads(line) for line in lantern.work(
    "ch70/synthetic.jsonl").read_text(encoding="utf-8").splitlines()]
kept = Dataset.from_list([{"anchor": r["anchor"],
                           "positive": r["positive"]}
                          for r in rows if r["round_trip"]])
dataset = concatenate_datasets([kept, train_pairs()])
with hw.peak() as peak:
    model, trainer = fit(dataset=dataset)
print(f"round-trip+hand: {len(dataset)} pairs,"
      f" {trainer.state.global_step} steps, {peak.seconds:.0f} s")

gold = [q for q in data.questions() if q["doc_ids"]]
text = corpus()
wanted = [q["passage_ids"] for q in gold]


def run(m):
    docs = m.encode_document(list(text.values()),
                             normalize_embeddings=True)
    vecs = m.encode_query([q["question"] for q in gold],
                          normalize_embeddings=True)
    return search(vecs, docs, list(text), k=10)


ranked = {"round-trip+hand": run(model),
          "synthetic+hand": run(SentenceTransformer(
              str(lantern.work("ch70/bge-synthetic+hand"))))}
rr = {}
for name, r in ranked.items():
    s = score_run(r, wanted)
    rr[name] = [score_run([x], [w])["mrr@10"]
                for x, w in zip(r, wanted)]
    print(f"{name:<16} R@5 {s['recall@5']:.3f}"
          f"  MRR@10 {s['mrr@10']:.3f}")
d = bootstrap_ci(rr["round-trip+hand"], rr["round-trip+hand"],
                 metric=lambda t, p: float(p.mean()),
                 y_pred_b=rr["synthetic+hand"])
print(f"difference {d['diff']:+.3f}"
      f" ({d['low']:+.3f} to {d['high']:+.3f})")
