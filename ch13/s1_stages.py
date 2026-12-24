from transformers import pipeline

clf = pipeline(
    "text-classification",
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    device="cpu")
text = "The zipper broke on the first night."
print(type(clf).__name__, clf.device, clf.model.dtype)
print("call:", clf(text))
x = clf.preprocess(text)
print("preprocess:", tuple(x["input_ids"].shape), *x)
y = clf.forward(x)
print("forward:", y["logits"])
print("postprocess:", clf.postprocess(y))
pre, fwd, post = clf._sanitize_parameters(truncation=True,
                                          top_k=None)
print("routing:", pre, fwd, post)
