import json
import os
from pathlib import Path

import spaces          # before torch: on ZeroGPU it patches CUDA
import gradio as gr
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import pipeline

SRC = os.getenv("MODEL_DIR", "your-name")    # owner, or a folder
cfg = json.loads((Path(__file__).parent / "passages.json")
                 .read_text(encoding="utf-8"))
texts = [p["text"] for p in cfg["passages"]]
gpu = torch.cuda.is_available()
device = "cuda" if gpu else "cpu"
retriever = SentenceTransformer(f"{SRC}/handbook-retriever",
                                device=device)
reranker = CrossEncoder(cfg["reranker"], device=device)
chat = pipeline("text-generation", f"{SRC}/lantern-assistant",
                device=device,
                dtype="auto" if gpu else torch.float32)
index = retriever.encode_document(texts, convert_to_tensor=True,
                                  normalize_embeddings=True)


@spaces.GPU(duration=30)
def answer(question: str) -> str:
    """Answer from the shop's public handbook, or refuse."""
    q = retriever.encode_query([question], convert_to_tensor=True,
                               normalize_embeddings=True)
    top = (index @ q.T).squeeze(1).topk(10).indices.tolist()
    scores = reranker.predict([(question, texts[i]) for i in top])
    best = sorted(zip(scores.tolist(), top), reverse=True)[:3]
    if best[0][0] < cfg["threshold"]:         # the gate of 70.6
        return cfg["refusal"]
    found = "\n\n".join(f"[{cfg['passages'][i]['doc_id']}] "
                        f"{texts[i]}" for _, i in best)
    user = f"Handbook passages:\n\n{found}\n\nQuestion: {question}"
    out = chat([{"role": "system", "content": cfg["system"]},
                {"role": "user", "content": user}],
               max_new_tokens=96, do_sample=False)
    return out[0]["generated_text"][-1]["content"]


demo = gr.Interface(answer, gr.Textbox(label="Question"),
                    gr.Textbox(label="Answer"),
                    title="Larch & Lantern handbook search",
                    flagging_mode="never")

if __name__ == "__main__":
    demo.launch()
