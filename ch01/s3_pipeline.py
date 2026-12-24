from transformers import pipeline

clf = pipeline(
    "text-classification",
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english")
reviews = ["Great boots. Comfortable from the first mile.",
           "The tent pole snapped on the first night.",
           "The tent kept us dry through two nights of rain."]
for review, out in zip(reviews, clf(reviews)):
    print(f"{out['label']:8} {out['score']:.3f}  {review}")
