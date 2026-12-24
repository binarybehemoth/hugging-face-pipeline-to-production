import gradio as gr
from gradio_client import Client
from transformers import AutoModelForCausalLM, AutoTokenizer

from ch48.retriever import ensure_retriever
from ch70.search import HandbookSearch
from lantern import show

hs = HandbookSearch(ensure_retriever())
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B",
                                    padding_side="left")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B",
                                             device_map="auto")


def answer(question: str):
    """Answer a customer's question from the shop's handbook."""
    r = hs.answer([question], model, tok,
                  enable_thinking=False)[0]
    note = ("refused: no passage scored high enough"
            if r["refused"] else "source checked" if r["faithful"]
            else "WARNING: the tag names no passage shown")
    rows = [[p["doc_id"], p["title"] + ": " + p["heading"],
             round(p["score"], 2)] for p in r["passages"]]
    text = r["answer"].replace("\n", "\n\n")
    return text + f"\n\n*{note}*", rows


with gr.Blocks(title="Handbook search") as demo:
    gr.Markdown("## Larch & Lantern handbook search")
    box = gr.Textbox(label="Question", lines=2)
    ask = gr.Button("Ask", variant="primary")
    reply = gr.Markdown()
    table = gr.Dataframe(headers=["tag", "passage", "score"],
                         label="Passages the model read")
    ask.click(answer, inputs=box, outputs=[reply, table],
              api_name="answer")

if __name__ == "__main__":
    _, url, _ = demo.launch(server_name="127.0.0.1",
                            server_port=21700,
                            prevent_thread_lock=True, quiet=True)
    try:
        client = Client(url, verbose=False)
        for q in ["How long do I have to return a tent?",
                  "Do you offer a student discount?"]:
            text, rows = client.predict(q, api_name="/answer")
            show.say("Q: " + q)
            text = text.replace("\n\n", " / ")
            show.say("A: " + show.safe(text))
            print("  ", [(t, s) for t, _, s in rows["data"]])
    finally:
        demo.close(verbose=False)
