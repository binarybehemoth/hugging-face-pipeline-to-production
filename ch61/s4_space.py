import os
import shutil
import sys

from gradio_client import Client
from huggingface_hub import SpaceCard, SpaceCardData

import lantern
from ch38.router import ensure_router

folder = lantern.work("ch61/ticket-router-demo-gpu")
shutil.copy("s4_app.py", folder / "app.py")
(folder / "requirements.txt").write_text(
    "spaces\ntorch==2.13.0\ntransformers==5.27.1\n")
data = SpaceCardData(title="Ticket Router GPU", sdk="gradio",
                     sdk_version="6.34.0", python_version="3.12",
                     app_file="app.py")
card = SpaceCard.from_template(
    data, template_str="---\n{{ card_data }}\n---\n")
card.save(folder / "README.md")
print((folder / "requirements.txt").read_text().split())
back = SpaceCard.load(folder / "README.md").data
print(back.sdk, back.sdk_version, back.python_version,
      back.app_file)

os.environ["MODEL_REPO"] = str(ensure_router())   # not the Hub
sys.path.insert(0, str(folder))
import app                                  # the Space's app.py

_, url, _ = app.demo.launch(server_name="127.0.0.1",
                            server_port=21610,
                            prevent_thread_lock=True, quiet=True)
try:
    ticket = "My new stove arrived with a cracked valve."
    res = Client(url, verbose=False).predict(ticket,
                                             api_name="/route")
    print(app.device, {c["label"]: c["confidence"]
                       for c in res["confidences"]})
finally:
    app.demo.close(verbose=False)
