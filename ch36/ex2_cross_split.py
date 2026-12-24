import transformers
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline

from lantern import data

transformers.logging.set_verbosity_error()
train, test = data.tickets("train"), data.tickets("test")
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2", device="cpu")
E = model.encode([r["text"] for r in train],
                 normalize_embeddings=True)
T = model.encode([r["text"] for r in test],
                 normalize_embeddings=True)
twin = (T @ E.T).max(axis=1) >= 0.95
kept = [r for r, t in zip(test, twin) if not t]
dropped = [r for r, t in zip(test, twin) if t]
clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2),
                                    sublinear_tf=True),
                    LogisticRegression(max_iter=1000))
clf.fit([r["text"] for r in train], [r["label"] for r in train])
for name, rows in (("full test", test), ("without twins", kept),
                   ("the twins only", dropped)):
    pred = clf.predict([r["text"] for r in rows])
    acc = accuracy_score([r["label"] for r in rows], pred)
    print(f"{name:15} {len(rows):4} tickets  accuracy {acc:.3f}")
