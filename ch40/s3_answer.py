import collections
import re
import string

import numpy as np
from transformers import (AutoModelForQuestionAnswering, Trainer,
                          TrainingArguments)

import lantern
from ch40.squad import eval_windows, subsets, tok
from lantern import show

_, val = subsets()
windows = val.map(eval_windows, batched=True,
                  remove_columns=val.column_names)
model = AutoModelForQuestionAnswering.from_pretrained(
    lantern.work("ch40/qa-model"))
args = TrainingArguments(lantern.work("ch40/scratch"),
                         per_device_eval_batch_size=32,
                         report_to="none", disable_tqdm=True)
trainer = Trainer(model=model, args=args, processing_class=tok)
out = trainer.predict(
    windows.remove_columns(["example_id", "offset_mapping"]))
starts, ends = out.predictions
print("start and end logits:", starts.shape, ends.shape)
by_question = collections.defaultdict(list)
for k, qid in enumerate(windows["example_id"]):
    by_question[qid].append(k)
offsets = list(windows["offset_mapping"])


def best_span(example, n_best=20, max_tokens=30):
    """The highest start + end score over all of its windows."""
    best, text = -np.inf, ""
    for k in by_question[example["id"]]:
        off = offsets[k]
        for s in np.argsort(starts[k])[-n_best:]:
            for e in np.argsort(ends[k])[-n_best:]:
                if not s <= e < len(off) or e - s >= max_tokens:
                    continue       # reversed, padding, too long
                if off[s] is None or off[e] is None:
                    continue           # a question token
                if starts[k][s] + ends[k][e] > best:
                    best = starts[k][s] + ends[k][e]
                    text = example["context"][off[s][0]:off[e][1]]
    return text


def normalize(text):
    """Lowercase; drop punctuation, articles, extra spaces."""
    text = "".join(c for c in text.lower()
                   if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def f1(pred, gold):
    """Harmonic mean of word precision and recall."""
    p, g = normalize(pred).split(), normalize(gold).split()
    same = sum((collections.Counter(p) & collections.Counter(g))
               .values())
    if same == 0:
        return 0.0
    return 2 * same / (len(p) + len(g))


em = f = 0.0
misses = []
for ex in val:
    pred, golds = best_span(ex), ex["answers"]["text"]
    em += max(normalize(pred) == normalize(g) for g in golds)
    f += max(f1(pred, g) for g in golds)
    if normalize(pred) not in [normalize(g) for g in golds]:
        misses.append((ex["question"], pred, golds[0]))
print(f"exact match {100 * em / len(val):.1f},"
      f" F1 {100 * f / len(val):.1f} on {len(val)} questions")
for q, pred, gold in misses[:3]:
    show.say(f"Q: {q}\n  model: {pred!r} | gold: {gold!r}")
