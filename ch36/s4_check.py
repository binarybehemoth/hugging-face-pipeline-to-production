import collections
import json
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import lantern
from lantern import data, show

path = lantern.work("ch36/generated.jsonl")
rows = [json.loads(line) for line in open(path, encoding="utf-8")]
real = [r for r in data.tickets("train") if not r["noisy"]]
clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2),
                                    sublinear_tf=True),
                    LogisticRegression(max_iter=1000))
clf.fit([r["text"] for r in real], [r["label"] for r in real])
VOICE = re.compile(
    r"(?i)^(sure|here is|here's)|\[|customer[,.]|thank you for"
    r"|thanks for reaching|assist you"
    r"|(happy|glad|here) to (help|assist)")
seen = {re.sub(r"\W+", " ", r["shot"].lower()) for r in rows}


def verdict(row):
    text = " ".join(row["text"].split()).strip('"')
    key = re.sub(r"\W+", " ", text.lower())
    if VOICE.search(text):
        return "shop voice or meta text"
    if not text.endswith((".", "?", "!")):
        return "cut off"
    if not 4 <= len(text.split()) <= 60:
        return "too short or too long"
    if key in seen:
        return "copy"
    seen.add(key)
    if clf.predict([text])[0] != row["label"]:
        return "classifier disagrees"
    return "usable"


verdicts = [verdict(r) for r in rows]
show.table(collections.Counter(verdicts).most_common(),
           headers=["verdict", "tickets"])
ok = [r for r, v in zip(rows, verdicts) if v == "usable"]
per = collections.Counter(r["label"] for r in ok)
print("usable per intent:", [per[label] for label in data.LABELS])
wrong = sum(bool(VOICE.search(r["text"])) for r in real)
print(f"voice rule on real tickets: {wrong} of {len(real)} rejected")
for r in ok[:3]:
    flat = show.safe(" ".join(r["text"].split()))
    show.say(f"[{r['label']}] {show.cut(flat, 100)}")
