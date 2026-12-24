from sentence_transformers import SentenceTransformer

from lantern import show

INSTRUCTION = ("Represent this sentence for searching "
               "relevant passages: ")
model = SentenceTransformer("BAAI/bge-small-en-v1.5",
                            prompts={"query": INSTRUCTION})
text = "How long do I have to return a tent?"
plain, query = model.encode(text), model.encode_query(text)
print(f"cosine(encode, encode_query): "
      f"{model.similarity(plain, query).item():.3f}")
try:
    model.encode(text, prompt_name="search")
except ValueError as e:
    show.say(f"ValueError: {e}")
