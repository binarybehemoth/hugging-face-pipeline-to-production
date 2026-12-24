"""handler.py: the custom code of an Inference Endpoint."""
from typing import Any

from transformers import pipeline


class EndpointHandler:
    def __init__(self, path: str = ""):
        # once per replica: path is the repository's folder
        self.clf = pipeline("text-classification", model=path)

    def __call__(self, data: dict[str, Any]) -> list:
        # once per request: data is the JSON body as a dict
        texts = data["inputs"]
        if isinstance(texts, str):
            texts = [texts]
        if not (isinstance(texts, list) and texts
                and all(isinstance(t, str) for t in texts)):
            raise ValueError("inputs: str or list of str")
        params = data.get("parameters") or {}
        k = int(params.get("top_k", 1))
        results = self.clf(texts, top_k=k, truncation=True)
        return [[{"label": r["label"],
                  "score": round(r["score"], 4)} for r in result]
                for result in results]
