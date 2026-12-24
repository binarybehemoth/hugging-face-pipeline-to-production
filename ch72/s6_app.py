import json
import tempfile
import time

import gradio as gr
import soundfile as sf
import torch
from gradio_client import Client, handle_file
from PIL import Image

import lantern
from ch65.privacy import redact
from desk import Desk, speakable
from lantern import data, show

desk = Desk()                          # every model stays loaded
note, photo = data.voice_notes()[3], data.photos()[9]  # V-04 P-10
LOG = lantern.work("ch72/desk-log.jsonl")


def help_desk(audio, image):
    """A voice note and a product photo in; six results out."""
    text = desk.hear(audio)
    intent, p = desk.route(text)
    reply = desk.answer(text)
    with tempfile.NamedTemporaryFile(suffix=".wav",
                                     delete=False) as f:
        wav = f.name               # Gradio may serve temp files
    desk.speak(speakable(reply), wav)
    category, prob, about = desk.look(image)
    with open(LOG, "a", encoding="utf-8") as log:  # no names kept
        log.write(json.dumps({"intent": intent,
                              "note": redact(text)}) + "\n")
    return text, {intent: p}, reply, wav, {category: prob}, about


with gr.Blocks(title="Voice and vision help desk") as demo:
    gr.Markdown("## Larch & Lantern help desk")
    with gr.Row():
        audio = gr.Audio(type="filepath", label="Voice note")
        image = gr.Image(type="pil", label="Product photo")
    go = gr.Button("Help", variant="primary")
    with gr.Row():
        heard = gr.Textbox(label="Transcript", lines=3)
        intent = gr.Label(label="Intent")
    with gr.Row():
        reply = gr.Textbox(label="Draft reply", lines=3)
        spoken = gr.Audio(label="Spoken reply")
    with gr.Row():
        category = gr.Label(label="Category (a suggestion)")
        about = gr.Textbox(label="Description", lines=2)
    gr.Examples([[str(note["path"]), str(photo["path"])]],
                inputs=[audio, image])
    go.click(help_desk, inputs=[audio, image],
             outputs=[heard, intent, reply, spoken, category,
                      about], api_name="help")

if __name__ == "__main__":
    for what in ("first call, loads every model", "second call"):
        t = time.perf_counter()
        help_desk(str(note["path"]), Image.open(photo["path"]))
        print(f"{what}: {time.perf_counter() - t:.1f} s")
    _, url, _ = demo.launch(server_name="127.0.0.1",
                            server_port=21720,
                            prevent_thread_lock=True, quiet=True)
    try:
        client = Client(url, verbose=False)
        t = time.perf_counter()
        out = client.predict(handle_file(str(note["path"])),
                             handle_file(str(photo["path"])),
                             api_name="/help")
        text, intent, reply, wav, category, about = out
        print(f"{note['id']} and {photo['id']} through the app:"
              f" {time.perf_counter() - t:.1f} s")
        show.say("transcript: " + show.safe(text))
        print("intent:", intent["label"],
              f"{intent['confidences'][0]['confidence']:.2f}")
        show.say(f"reply ({sf.info(wav).duration:.1f} s spoken): "
                 + show.safe(reply.replace("\n", " ")))
        show.say(f"category: {category['label']} | description:"
                 f" {show.safe(about)}")
        last = LOG.read_text(encoding="utf-8").splitlines()[-1]
        print("end of the log line: ..." + last[-36:])
        peak = torch.cuda.max_memory_allocated() / 2**20
        print(f"peak GPU memory: {peak:,.0f} MB")
    finally:
        demo.close(verbose=False)
