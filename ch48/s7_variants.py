from sentence_transformers import (SentenceTransformer,
                                   mine_hard_negatives)
from sentence_transformers.sentence_transformer.losses import (
    CachedMultipleNegativesRankingLoss, MatryoshkaLoss,
    MultipleNegativesRankingLoss)

from ch48.retriever import (BASE, corpus, fit, gold_scores,
                            train_pairs)
from lantern import hw, show

hw.cap_gpu_memory()
rows = []


def report(name, model, seconds=0, mb=0):
    for dims in (384, 64):
        r = gold_scores(model, truncate_dim=dims)
        rows.append({"variant": name, "dims": dims,
                     "R@1": r["recall@1"], "R@5": r["recall@5"],
                     "MRR@10": r["mrr@10"], "s": round(seconds),
                     "MB": round(mb)})


base = SentenceTransformer(BASE)
report("base model", base)
triplets = mine_hard_negatives(
    train_pairs(), base, corpus=list(corpus().values()),
    range_min=10, range_max=50, relative_margin=0.05,
    num_negatives=1, batch_size=128, verbose=False)
del base
mnrl = MultipleNegativesRankingLoss
variants = {
    "MNRL, batch 16": {},
    "hard negatives, batch 8": {"dataset": triplets,
                                "batch_size": 8},
    "Matryoshka, batch 16": {
        "make_loss": lambda m: MatryoshkaLoss(
            m, mnrl(m), matryoshka_dims=[384, 256, 128, 64])},
    "cached MNRL, batch 64": {
        "make_loss": lambda m: CachedMultipleNegativesRankingLoss(
            m, mini_batch_size=16),
        "batch_size": 64, "learning_rate": 5e-5},
}
for name, kwargs in variants.items():
    with hw.peak() as p:
        model, trainer = fit(**kwargs)
    report(name, model, p.seconds, p.gpu_mb)
    del model, trainer
    hw.free()                      # gc and an empty GPU cache
show.table(rows)
