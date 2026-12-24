import gradio as gr
import httpx
from huggingface_hub import WebhookPayload, WebhooksServer

app = WebhooksServer(webhook_secret="larch-1234")


@app.add_webhook("/router")
async def retrain(payload: WebhookPayload):
    print("got", payload.event.scope, payload.repo.name)
    return {"retrain": payload.repo.type == "dataset"}


app.launch(prevent_thread_lock=True, share=False, quiet=True,
           server_name="127.0.0.1", server_port=21100)
repo = {"type": "dataset", "name": "your-name/router-log",
        "id": "1", "owner": {"id": "2"}, "private": True,
        "url": {"web": "-"}}
event = {"event": {"action": "update", "scope": "repo.content"},
         "repo": repo, "webhook": {"id": "3", "version": 3}}
url = "http://127.0.0.1:21100/webhooks/router"
try:
    for secret in ("wrong", "larch-1234"):
        r = httpx.post(url, json=event,
                       headers={"X-Webhook-Secret": secret})
        print(r.status_code, r.text)
finally:
    gr.close_all()
