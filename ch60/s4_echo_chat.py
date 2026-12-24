import gradio as gr
from gradio_client import Client


def reply(message: str, history: list[dict]) -> str:
    """Report what the chat function receives."""
    print(f"  got {message!r} after {len(history)} messages")
    for m in history:
        print(f"    {m['role']:<9} {m['content']!r}")
    return f"Noted: {len(message.split())} words."


chat = gr.ChatInterface(reply, title="Echo desk")
_, url, _ = chat.launch(server_name="127.0.0.1",
                        server_port=21602,
                        prevent_thread_lock=True, quiet=True)
try:
    client = Client(url, verbose=False)
    for text in ("Do you sell tent stakes?", "And pads?"):
        print("reply:", client.predict(text, api_name="/reply"))
finally:
    chat.close(verbose=False)
