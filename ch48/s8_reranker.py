import time

from sentence_transformers import (
    CrossEncoder, CrossEncoderTrainer,
    CrossEncoderTrainingArguments, SentenceTransformer,
    mine_hard_negatives)
from sentence_transformers.cross_encoder.losses import (
    BinaryCrossEntropyLoss)
from transformers import PrinterCallback, set_seed

import lantern
from ch25.index import ensure_index, score_run, search
from ch26.rerank import MODEL_ID, load, rerank
from ch48.retriever import corpus, ensure_retriever, train_pairs
from lantern import data, hw, show

hw.cap_gpu_memory()
text = corpus()
retriever = SentenceTransformer(str(ensure_retriever()))
pairs = train_pairs().rename_columns({"anchor": "query",
                                      "positive": "passage"})
train = mine_hard_negatives(
    pairs, retriever, corpus=list(text.values()),
    range_min=5, range_max=40, relative_margin=0.05,
    num_negatives=3, output_format="labeled-pair",
    batch_size=128, verbose=False)
print(train.num_rows, "rows", train.column_names,
      sum(train["label"]), "with label 1")

set_seed(0)                                 # before loading
model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")
args = CrossEncoderTrainingArguments(
    output_dir=str(lantern.work("ch48/runs")), num_train_epochs=1,
    per_device_train_batch_size=32, learning_rate=2e-5,
    warmup_steps=0.1, save_strategy="no", report_to="none",
    disable_tqdm=True, seed=0)
trainer = CrossEncoderTrainer(model=model, args=args,
                              train_dataset=train,
                              loss=BinaryCrossEntropyLoss(model))
trainer.remove_callback(PrinterCallback)
with hw.peak() as p:
    trainer.train()
tuned = lantern.work("ch48/reranker-handbook")
model.save_pretrained(str(tuned))
print(f"{trainer.state.global_step} steps in {p.seconds:.0f} s, "
      f"peak GPU {p.gpu_mb:,.0f} MB")

# rerank the tuned retriever's top 20 for the 72 gold questions
qs = [q for q in data.questions() if q["passage_ids"]]
gold = [q["passage_ids"] for q in qs]
ids, matrix = ensure_index(ensure_retriever())
vecs = retriever.encode_query([q["question"] for q in qs],
                              normalize_embeddings=True)
top = [[i for i, _ in hits]
       for hits in search(vecs, matrix, ids, k=20)]


def row(name, ranked, ms):
    r = score_run(ranked, gold)
    return {"run": name, "R@1": r["recall@1"],
            "R@5": r["recall@5"], "MRR@10": r["mrr@10"],
            "ms/question": round(ms)}


rows = [row("tuned retriever, top 20", top, 0)]
for name, model_id in [("+ reranker, untuned", MODEL_ID),
                       ("+ reranker, tuned", str(tuned))]:
    load(model_id)                          # load before timing
    start = time.perf_counter()
    ranked = [[i for i, _ in rerank(q["question"],
                                    {i: text[i] for i in cand},
                                    model_id=model_id)]
              for q, cand in zip(qs, top)]
    ms = (time.perf_counter() - start) * 1000 / len(qs)
    rows.append(row(name, ranked, ms))
show.table(rows)
