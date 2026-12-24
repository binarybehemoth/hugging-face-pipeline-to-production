import time
from threading import Thread

import gradio as gr
import torch
from gradio_client import Client
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          TextIteratorStreamer)

from lantern import data, show

model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id,
                                             dtype=torch.float32)


def text_of(content):      # str from the API, blocks from a page
    if isinstance(content, str):
        return content
    return " ".join(b["text"] for b in content if "text" in b)


def lantern_chat(message: str, history: list[dict]):
    msgs = [{"role": "system", "content": data.SYSTEM_PROMPT}]
    msgs += [{"role": m["role"], "content": text_of(m["content"])}
             for m in history]
    msgs.append({"role": "user", "content": message})
    inputs = tok.apply_chat_template(
        msgs, add_generation_prompt=True, return_tensors="pt",
        return_dict=True)
    streamer = TextIteratorStreamer(tok, skip_prompt=True,
                                    skip_special_tokens=True)
    Thread(target=model.generate, kwargs=dict(
        **inputs, streamer=streamer, max_new_tokens=60,
        do_sample=False)).start()
    text = ""
    for piece in streamer:
        text += piece
        yield text              # each yield replaces the last


chat = gr.ChatInterface(lantern_chat, title="Lantern")
_, url, _ = chat.launch(server_name="127.0.0.1",
                        server_port=21603,
                        prevent_thread_lock=True, quiet=True)
try:
    client = Client(url, verbose=False)
    t0 = time.perf_counter()
    job = client.submit("How long do I have to return a tent?",
                        api_name="/lantern_chat")
    updates = list(job)                 # every streamed value
    seconds = time.perf_counter() - t0
    print(f"{len(updates)} updates in {seconds:.0f} s")
    show.say("last: " + show.safe(updates[-1]))
finally:
    chat.close(verbose=False)
