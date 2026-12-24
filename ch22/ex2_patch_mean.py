"""Exercise 2: pooled summary token against the mean of the patches."""
import numpy as np
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from transformers import pipeline

beans = load_dataset("AI-Lab-Makerere/beans")
fe = pipeline("image-feature-extraction",
              model="facebook/dinov2-small")


def embed(images, pool):
    out = fe(images, pool=pool, batch_size=32)
    if pool:
        v = np.array([np.asarray(x)[0] for x in out])
    else:                                   # (1, 257, 384) each
        v = np.array([np.asarray(x)[0, 1:].mean(0) for x in out])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


y_test = np.array(beans["test"]["labels"])
y_all = np.array(beans["train"]["labels"])
order = np.random.default_rng(0).permutation(len(y_all))
idx = np.concatenate([order[y_all[order] == c][:32]
                      for c in range(3)])
for pool in (True, False):
    x_test = embed(list(beans["test"]["image"]), pool)
    x = embed(list(beans["train"].select(idx)["image"]), pool)
    probe = LogisticRegression(max_iter=2000).fit(x, y_all[idx])
    name = "pooled token" if pool else "mean of patches"
    print(f"{name:16} {probe.score(x_test, y_test):.3f}")
