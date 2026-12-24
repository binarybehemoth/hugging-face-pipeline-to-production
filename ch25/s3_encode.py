from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2")
text = "Where is my order?"
one = model.encode(text)
print("one string:", one.shape)
batch = model.encode([text, "My parcel has not arrived."],
                     convert_to_tensor=True)
print("tensor:", tuple(batch.shape), batch.dtype, batch.device)
tokens = model.encode(text, output_value="token_embeddings")
print("token vectors:", tuple(tokens.shape))
print("prompts:", model.prompts)
same = [bool((model.encode_query(text) == one).all()),
        bool((model.encode_document(text) == one).all())]
print("encode_query, encode_document identical:", same)
