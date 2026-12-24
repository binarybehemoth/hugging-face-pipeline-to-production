from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from lantern import data

train, test = data.tickets("train"), data.tickets("test")
gold = [r["label"] for r in test]
tfidf = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
    LogisticRegression(max_iter=1000))
tfidf.fit([r["text"] for r in train], [r["label"] for r in train])
pred = tfidf.predict([r["text"] for r in test])
print(f"accuracy {accuracy_score(gold, pred):.3f}, macro-F1",
      f"{f1_score(gold, pred, average='macro'):.3f}")
per = f1_score(gold, pred, average=None, labels=data.LABELS)
low = sorted(zip(per, data.LABELS))[:3]
print("lowest F1:", ", ".join(f"{lab} {f:.2f}" for f, lab in low))
