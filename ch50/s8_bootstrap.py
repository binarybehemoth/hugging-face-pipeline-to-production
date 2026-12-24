import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import lantern
from ch50.metrics import bootstrap_ci, mcnemar
from lantern import data

gold = [r["label"] for r in data.tickets("test")]
router = json.loads(
    lantern.work("ch50/test_predictions.json").read_text())
for metric in ("accuracy", "macro_f1"):
    ci = bootstrap_ci(gold, router, metric)    # 2,000 resamples
    print(f"router {metric:9} {ci['value']:.3f}"
          f"  95% CI {ci['low']:.3f}-{ci['high']:.3f}")
tfidf = make_pipeline(                         # section 37.6
    TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
    LogisticRegression(max_iter=1000))
train = data.tickets("train")
tfidf.fit([r["text"] for r in train], [r["label"] for r in train])
base = tfidf.predict([r["text"] for r in data.tickets("test")])
d = bootstrap_ci(gold, router, y_pred_b=base)  # same resamples
m = mcnemar(gold, router, base)
print(f"router - TF-IDF  {d['diff']:+.3f}  95% CI {d['low']:+.3f}"
      f" to {d['high']:+.3f} ({d['p_le_0']:.1%} <= 0)")
print(f"McNemar: only router right {m['a_only']}, only TF-IDF"
      f" {m['b_only']}, p = {m['p']:.5f}")
w = [bootstrap_ci(gold[:n], router[:n]) for n in (100, 300, 600)]
print("CI width at 100 / 300 / 600 tickets:",
      " / ".join(f"{c['high'] - c['low']:.3f}" for c in w))
