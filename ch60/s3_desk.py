import gradio as gr
from gradio_client import Client

desk_total = {"n": 0}              # module level: shared by all


def add_ticket(text, tickets):
    desk_total["n"] += 1
    tickets = tickets + [text]     # a new list for this session
    return tickets, f"{len(tickets)} this session", ""


with gr.Blocks(title="Support desk") as desk:
    gr.Markdown("## Larch & Lantern support desk")
    tickets = gr.State([])                       # per session
    with gr.Row():
        with gr.Column(scale=3):
            box = gr.Textbox(label="Ticket", lines=2)
            send = gr.Button("Add", variant="primary")
        with gr.Column(scale=1):
            count = gr.Markdown("0 this session")
            reset = gr.Button("Clear")
    send.click(add_ticket, inputs=[box, tickets],
               outputs=[tickets, count, box], api_name="add")
    box.submit(add_ticket, inputs=[box, tickets],
               outputs=[tickets, count, box],
               api_visibility="private")
    reset.click(lambda t: ([], "0 this session"), inputs=tickets,
                outputs=[tickets, count], api_name="clear")

_, url, _ = desk.launch(server_name="127.0.0.1",
                        server_port=21601,
                        prevent_thread_lock=True, quiet=True)
try:
    a, b = Client(url, verbose=False), Client(url, verbose=False)
    info = a.view_api(print_info=False, return_format="dict")
    print("endpoints:", list(info["named_endpoints"]))
    print("a:", a.predict("Where is LL-48213?", api_name="/add"))
    print("a:", a.predict("Refund my stove", api_name="/add"))
    print("b:", b.predict("Ship to Canada?", api_name="/add"))
    print("a:", a.predict(api_name="/clear"))
    print("desk total:", desk_total["n"])
finally:
    desk.close(verbose=False)
