"""Chapter 50: metrics for the shop's classifiers, with error bars."""
import math

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             f1_score,
                             precision_recall_fscore_support)

from lantern import data


def _order(y_true, y_pred, labels):
    """The label order: given, the shop's intents, or sorted."""
    if labels is not None:
        return list(labels)
    seen = set(y_true) | set(y_pred)
    if seen <= set(data.LABELS):
        return list(data.LABELS)
    return sorted(seen)


def report(y_true, y_pred, labels=None) -> dict:
    """Accuracy, F1 averages, per-class scores and the confusion
    matrix (rows = truth) for names or ids; prints nothing."""
    labels = _order(y_true, y_pred, labels)
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None,
        zero_division=0)
    per_class = {
        lab: {"precision": float(p[i]), "recall": float(r[i]),
              "f1": float(f[i]), "support": int(s[i])}
        for i, lab in enumerate(labels)}
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f.mean()),
        "weighted_f1": float(np.average(f, weights=s)),
        "per_class": per_class,
        "confusion": confusion_matrix(
            y_true, y_pred, labels=labels).tolist()}


def _scorer(metric):
    if callable(metric):
        return metric
    if metric == "accuracy":
        return lambda t, p: float(np.mean(t == p))
    if metric == "macro_f1":
        return lambda t, p: float(f1_score(
            t, p, average="macro", zero_division=0))
    raise ValueError(f"metric {metric!r}: use 'accuracy', "
                     "'macro_f1' or a function (y_true, y_pred)")


def bootstrap_ci(y_true, y_pred, metric="accuracy", n_boot=2000,
                 seed=0, alpha=0.05, y_pred_b=None) -> dict:
    """Percentile bootstrap over examples. With y_pred_b: the
    difference a - b on the same resampled examples."""
    score = _scorer(metric)
    t, a = np.asarray(y_true), np.asarray(y_pred)
    b = None if y_pred_b is None else np.asarray(y_pred_b)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        i = rng.integers(0, len(t), len(t))   # draw with repeats
        s = score(t[i], a[i])
        stats.append(s if b is None else s - score(t[i], b[i]))
    low, high = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    if b is None:
        return {"value": score(t, a), "low": float(low),
                "high": float(high), "n_boot": n_boot}
    return {"diff": score(t, a) - score(t, b), "low": float(low),
            "high": float(high),
            "p_le_0": float(np.mean(np.asarray(stats) <= 0)),
            "n_boot": n_boot}


def mcnemar(y_true, y_pred_a, y_pred_b) -> dict:
    """Exact McNemar test: tickets only A got right, only B got
    right, and the two-sided binomial p-value."""
    t = np.asarray(y_true)
    a_ok = np.asarray(y_pred_a) == t
    b_ok = np.asarray(y_pred_b) == t
    a_only = int((a_ok & ~b_ok).sum())
    b_only = int((~a_ok & b_ok).sum())
    n, k = a_only + b_only, min(a_only, b_only)
    tail = sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n
    return {"a_only": a_only, "b_only": b_only,
            "p": min(1.0, 2 * tail) if n else 1.0}
