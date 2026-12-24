import collections
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from lantern import data

mine = [
    "Your Quarry Falls team deserves a raise, best service all year.",
    "Are you hiring seasonal warehouse staff this spring?",
    "Can I buy a gift card and have it emailed to my brother?",
    "Do you have a physical store I can visit in Portland?",
    "Our scout troop would love a donation for the spring trip.",
    "The checkout page keeps freezing on my phone browser.",
    "I run a trail blog and would like to talk about a partnership.",
    "Is there a phone number for the head office?",
    "Love the new catalog photos, especially the canyon shots.",
    "Who do I contact about a wholesale account for my shop?",
]
real = [r for r in data.tickets("train") if not r["noisy"]]
clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2),
                                    sublinear_tf=True),
                    LogisticRegression(max_iter=1000))
clf.fit([r["text"] for r in real], [r["label"] for r in real])
VOICE = re.compile(
    r"(?i)^(sure|here is|here's)|\[|customer[,.]|thank you for"
    r"|thanks for reaching|assist you"
    r"|(happy|glad|here) to (help|assist)")
pred = clf.predict(mine)
for text, p in zip(mine, pred):
    voice = "voice!" if VOICE.search(text) else ""
    print(f"{p:16} {voice:6} {text[:44]}")
print(collections.Counter(pred))
share = sum(r["label"] == "other" for r in real) / len(real)
print(f"share of 'other' in the clean training tickets: {share:.1%}")
