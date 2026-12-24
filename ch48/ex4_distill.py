"""Exercise 4: distill the tuned reranker into bge-small."""
from sentence_transformers import (CrossEncoder, SentenceTransformer,
                                   mine_hard_negatives)
from sentence_transformers.sentence_transformer.losses import (
    MarginMSELoss)

import lantern
from ch48.retriever import BASE, corpus, fit, gold_scores, train_pairs
from lantern import hw

hw.cap_gpu_memory()
base = SentenceTransformer(BASE)
triplets = mine_hard_negatives(
    train_pairs(), base, corpus=list(corpus().values()),
    range_min=10, range_max=50, relative_margin=0.05,
    num_negatives=1, batch_size=128, verbose=False)
del base
teacher = CrossEncoder(str(lantern.work("ch48/reranker-handbook")))
pos = teacher.predict(list(zip(triplets["anchor"],
                               triplets["positive"])))
neg = teacher.predict(list(zip(triplets["anchor"],
                               triplets["negative"])))
print(f"{len(pos)} triplets; teacher prefers the positive in"
      f" {(pos > neg).mean():.1%}; mean margin {(pos - neg).mean():.2f}")
del teacher
hw.free()
for divisor in (20.0, 5.0):          # logits -> cosine units
    data = triplets.add_column("label",
                               ((pos - neg) / divisor).tolist())
    with hw.peak() as p:
        model, trainer = fit(dataset=data, make_loss=MarginMSELoss,
                             batch_size=8)
    g = gold_scores(model)
    print(f"margin / {divisor:.0f}: {trainer.state.global_step} steps,"
          f" {p.seconds:.0f} s, recall@1 {g['recall@1']:.3f},"
          f" recall@5 {g['recall@5']:.3f}, MRR@10 {g['mrr@10']:.3f}")
    del model, trainer
    hw.free()
