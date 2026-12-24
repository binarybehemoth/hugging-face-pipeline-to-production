"""Answer 3: a gr.BrowserState counter; what a client sees of it."""
import gradio as gr
from gradio_client import Client


def count(n):
    n = (n or 0) + 1
    return n, f"{n} ticket(s) in this browser"


with gr.Blocks() as desk:
    seen = gr.BrowserState(0, storage_key="desk-count")
    label = gr.Markdown()
    gr.Button("Add").click(count, seen, [seen, label], api_name="add")

_, url, _ = desk.launch(server_name="127.0.0.1", server_port=21601,
                        prevent_thread_lock=True, quiet=True)
try:
    client = Client(url, verbose=False)
    info = client.view_api(print_info=False, return_format="dict")
    ep = info["named_endpoints"]["/add"]
    print("parameters:", [p["parameter_name"] for p in ep["parameters"]])
    print("call 1:", client.predict(0, api_name="/add"))
    print("call 2:", client.predict(0, api_name="/add"))
    print("call 3:", client.predict(41, api_name="/add"))
finally:
    desk.close(verbose=False)
