import os

import spaces          # before torch: on ZeroGPU it patches CUDA
import gradio as gr
import torch
from transformers import pipeline

MODEL = os.getenv("MODEL_REPO", "your-name/ticket-router")
WHERE = os.getenv("HF_SPACE_ID", "this machine")
device = "cuda" if torch.cuda.is_available() else "cpu"
clf = pipeline("text-classification", model=MODEL, top_k=3,
               device=device)            # placed at module level


@spaces.GPU(duration=10)
def route(ticket: str) -> dict[str, float]:
    """Route a support ticket to one of eight intents."""
    top3 = clf([ticket])[0]
    return {d["label"]: round(d["score"], 4) for d in top3}


demo = gr.Interface(
    fn=route, inputs=gr.Textbox(label="Ticket", lines=3),
    outputs=gr.Label(label="Intent", num_top_classes=3),
    title="Larch & Lantern ticket router",
    description=f"Running on {WHERE}, device {device}.",
    flagging_mode="never")

if __name__ == "__main__":
    demo.launch()
