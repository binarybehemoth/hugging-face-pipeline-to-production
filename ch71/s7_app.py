from gradio_client import Client

import lantern
from assistant_app import demo
from ch57.llama import llama_server
from lantern import show

questions = ["Where is my parcel? The order is LL-48225.",
             "Can I return a stove after I used it once?",
             "hello??"]
gguf = lantern.work("ch71/lantern-1.7b-q4_k_m.gguf")
with llama_server(gguf, port=21711):          # SERVER of the app
    _, url, _ = demo.launch(server_name="127.0.0.1",
                            server_port=21710,
                            prevent_thread_lock=True, quiet=True)
    try:
        client = Client(url, verbose=False)
        for q in questions:
            answer = client.predict(q, api_name="/respond")
            show.say("> " + q)
            show.say(show.safe(answer), indent="  ")
    finally:
        demo.close(verbose=False)
