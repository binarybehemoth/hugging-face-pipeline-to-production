import gradio as gr
from gradio_client import Client

from ch56.server import local_server
from lantern import show

model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"
with local_server(model_id, port=21607, device="cpu",
                  dtype="float32") as base:
    demo = gr.load_chat(base + "/v1/", model=model_id,
                        token="not-needed")
    _, url, _ = demo.launch(server_name="127.0.0.1",
                            server_port=21604, show_error=True,
                            prevent_thread_lock=True, quiet=True)
    try:
        client = Client(url, verbose=False)
        for text in ("Is a down jacket warm when wet?",
                     "And a fleece jacket?"):
            try:
                reply = client.predict(
                    {"text": text, "files": []},
                    api_name="/open_api_stream")
                show.say(show.cut(show.safe(reply), 105))
            except Exception as e:
                show.say(f"{type(e).__name__}: "
                         + show.cut(str(e), 90))
    finally:
        demo.close(verbose=False)
