import time

import gradio as gr
from gradio_client import Client


def slow_route(ticket: str) -> str:
    time.sleep(1.0)                 # stands in for one model call
    return "shipping"


for limit in (1, 4):
    with gr.Blocks() as demo:
        box, out = gr.Textbox(), gr.Textbox()
        gr.Button("Route").click(slow_route, box, out,
                                 concurrency_limit=limit)
    demo.queue(max_size=20)         # refuse jobs beyond 20
    _, url, _ = demo.launch(server_name="127.0.0.1",
                            server_port=21606,
                            prevent_thread_lock=True, quiet=True)
    try:
        client = Client(url, verbose=False)
        t0 = time.perf_counter()
        jobs = [client.submit(f"ticket {i}",
                              api_name="/slow_route")
                for i in range(8)]
        results = [job.result() for job in jobs]
        seconds = time.perf_counter() - t0
        print(f"concurrency_limit={limit}: 8 calls of 1 s took"
              f" {seconds:.1f} s")
    finally:
        demo.close(verbose=False)
