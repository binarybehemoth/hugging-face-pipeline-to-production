"""Companion of the pitfall box in 25.3.3 (quoted, not printed):
text past max_seq_length is cut without a warning from encode."""
from sentence_transformers import SentenceTransformer

from lantern import data

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2")
texts = [p["text"] for p in data.passages()]
lengths = [len(model.tokenizer(t)["input_ids"]) for t in texts]
limit = model.max_seq_length
print("max_seq_length:", limit)
print(f"{sum(n > limit for n in lengths)} of {len(texts)} "
      f"passages are longer; the longest: {max(lengths)} tokens")
longest = texts[lengths.index(max(lengths))]
changed = longest + " Staff discount code: MARMOT."
same = (model.encode(longest) == model.encode(changed)).all()
print("the added sentence changes the vector:", not same)
