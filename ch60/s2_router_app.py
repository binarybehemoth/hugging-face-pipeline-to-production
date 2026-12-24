import gradio as gr
from gradio_client import Client
from transformers import pipeline

from ch38.router import ensure_router

clf = pipeline("text-classification", model=str(ensure_router()),
               device="cpu", top_k=3)


def route(ticket: str) -> dict[str, float]:
    """Route a support ticket to one of eight intents.

    Args:
        ticket: The customer's message.
    """
    top3 = clf([ticket])[0]           # a list in, a list out
    return {d["label"]: round(d["score"], 4) for d in top3}


demo = gr.Interface(
    fn=route,
    inputs=gr.Textbox(label="Ticket", lines=3),
    outputs=gr.Label(label="Intent", num_top_classes=3),
    title="Larch & Lantern ticket router",
    examples=["My tent pole snapped on the first night.",
              "Where is order LL-48213?"],
    flagging_mode="never")

if __name__ == "__main__":
    _, url, _ = demo.launch(server_name="127.0.0.1",
                            server_port=21600,
                            prevent_thread_lock=True, quiet=True)
    try:
        res = Client(url, verbose=False).predict(
            "I was charged twice for my sleeping bag.",
            api_name="/route")
        for c in res["confidences"]:
            print(f"{c['label']:<8} {c['confidence']:.3f}")
    finally:
        demo.close(verbose=False)
