import numpy as np
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from transformers import pipeline

beans = load_dataset("AI-Lab-Makerere/beans")
fe = pipeline("image-feature-extraction",
              model="facebook/dinov2-small")
leaf = beans["test"][0]["image"]
print(np.shape(fe(leaf)), np.shape(fe(leaf, pool=True)))


def embed(images):                          # one unit vector each
    out = fe(images, pool=True, batch_size=32)
    v = np.array([np.asarray(x)[0] for x in out])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


x_test = embed(list(beans["test"]["image"]))
y_test = np.array(beans["test"]["labels"])
y_all = np.array(beans["train"]["labels"])
order = np.random.default_rng(0).permutation(len(y_all))
for n in (8, 32, 1000):                     # images per class
    idx = np.concatenate([order[y_all[order] == c][:n]
                          for c in range(3)])
    x = embed(list(beans["train"].select(idx)["image"]))
    probe = LogisticRegression(max_iter=2000).fit(x, y_all[idx])
    acc = probe.score(x_test, y_test)
    print(f"{len(idx):5} images: {acc:.3f}")
