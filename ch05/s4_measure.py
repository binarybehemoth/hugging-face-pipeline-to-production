from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from transformers import pipeline

from lantern import data, hw, show

train, test = data.tickets("train"), data.tickets("test")[:200]
texts = [r["text"] for r in test]
gold = [r["label"] for r in test]
def accuracy(preds):
    return sum(p == g for p, g in zip(preds, gold)) / len(gold)

majority = Counter(r["label"] for r in train).most_common(1)[0][0]
router = pipeline(
    "zero-shot-classification",
    model="MoritzLaurer/ModernBERT-base-zeroshot-v2.0")
with hw.peak() as p:
    outs = router(texts, candidate_labels=list(data.LABELS),
                  batch_size=16)
zero_shot = [o["labels"][0] for o in outs]
tfidf = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
    LogisticRegression(max_iter=1000))
tfidf.fit([r["text"] for r in train], [r["label"] for r in train])
rows = [("majority class", [majority] * len(gold)),
        ("zero-shot pipeline", zero_shot),
        ("TF-IDF + logistic regr.", tfidf.predict(texts))]
show.table([{"method": m, "accuracy": accuracy(preds)}
            for m, preds in rows])
ms = p.seconds / len(texts) * 1000
print(f"zero-shot: {ms:.0f} ms a ticket,",
      f"peak GPU {p.gpu_mb:,.0f} MB")
