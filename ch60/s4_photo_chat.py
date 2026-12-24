import gradio as gr
import torch
from gradio_client import Client, handle_file
from PIL import Image
from transformers import pipeline

from lantern import data, show

vlm = pipeline("image-text-to-text",
               model="HuggingFaceTB/SmolVLM-256M-Instruct",
               device="cpu", dtype=torch.float32)


def look(message: dict, history: list[dict]) -> str:
    files = message["files"]             # paths on the server
    if not files:
        return "Please attach a photo of the product."
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": Image.open(files[0])},
        {"type": "text", "text": message["text"]}]}]
    out = vlm(text=msgs, max_new_tokens=40,
              processor_kwargs={"do_image_splitting": False})
    return out[0]["generated_text"][-1]["content"].strip()


chat = gr.ChatInterface(look, multimodal=True, title="Photo desk")
_, url, _ = chat.launch(server_name="127.0.0.1",
                        server_port=21605,
                        prevent_thread_lock=True, quiet=True)
try:
    client = Client(url, verbose=False)
    photo = data.photos()[0]           # a generated catalog photo
    print("photo:", photo["product"])
    for files in ([handle_file(str(photo["path"]))], []):
        reply = client.predict(
            {"text": "What is in this picture?", "files": files},
            api_name="/look")
        show.say(f"{len(files)} file(s) -> " + show.safe(reply))
finally:
    chat.close(verbose=False)
