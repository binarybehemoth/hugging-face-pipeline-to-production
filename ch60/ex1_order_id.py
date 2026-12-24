"""Answer 1: the router app with a second output, the order id."""
import re

import gradio as gr
from gradio_client import Client

from s2_router_app import route

ORDER = re.compile(r"LL-\d{5}")


def route_and_order(ticket: str) -> tuple[dict, str]:
    """Route a ticket and find its order id.

    Args:
        ticket: The customer's message.
    """
    match = ORDER.search(ticket.upper())
    return route(ticket), match.group(0) if match else "none"


demo = gr.Interface(
    route_and_order, gr.Textbox(label="Ticket"),
    [gr.Label(label="Intent", num_top_classes=3),
     gr.Textbox(label="Order id")], flagging_mode="never")
_, url, _ = demo.launch(server_name="127.0.0.1", server_port=21600,
                        prevent_thread_lock=True, quiet=True)
try:
    client = Client(url, verbose=False)
    for text in ("Where is ll-48213? It is late.",
                 "Do you sell tent stakes?"):
        intent, order = client.predict(text,
                                       api_name="/route_and_order")
        print(f"{intent['label']:<16} {order}")
finally:
    demo.close(verbose=False)
