from sentence_transformers import SentenceTransformer

from lantern import show

for backend in ("onnx", "openvino"):
    try:
        SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                            backend=backend)
    except Exception as e:
        show.say(f"{backend}: {type(e).__name__}: {e}".split(". ")[0])
