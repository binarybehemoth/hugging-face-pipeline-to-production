"""Answer 2: two listeners that share one concurrency_id wait for each other."""
import time

import gradio as gr
from gradio_client import Client


def route_a(ticket: str) -> str:
    time.sleep(1.0)
    return "a"


def route_b(ticket: str) -> str:
    time.sleep(1.0)
    return "b"


for shared in (False, True):
    with gr.Blocks() as demo:
        box, out = gr.Textbox(), gr.Textbox()
        kw = dict(concurrency_limit=1)
        gr.Button("A").click(route_a, box, out, **kw,
                             concurrency_id="gpu" if shared else None)
        gr.Button("B").click(route_b, box, out, **kw,
                             concurrency_id="gpu" if shared else None)
    _, url, _ = demo.launch(server_name="127.0.0.1", server_port=21606,
                            prevent_thread_lock=True, quiet=True)
    try:
        client = Client(url, verbose=False)
        t0 = time.perf_counter()
        jobs = [client.submit("t", api_name=name)
                for name in ("/route_a", "/route_b") * 4]
        [job.result() for job in jobs]
        print(f"shared id={shared}: 8 calls took"
              f" {time.perf_counter() - t0:.1f} s")
    finally:
        demo.close(verbose=False)
