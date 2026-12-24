import json
import os
import shutil
import sys
import time

from gradio_client import Client
from huggingface_hub import SpaceCard, SpaceCardData

import lantern
from ch70.search import RERANKER, RULE
from ch74.release import OWNER, PLAN, build
from lantern import data, show

for item in PLAN[2:4]:          # retriever and assistant folders
    build(item)
folder = lantern.work("ch74/release/handbook-search-demo")
shutil.copy("space_app.py", folder / "app.py")
public = {d["id"] for d in data.handbook(audience="public")}
passages = [{"doc_id": p["doc_id"], "text": p["text"]}
            for p in data.passages() if p["doc_id"] in public]
(folder / "passages.json").write_text(json.dumps({
    "system": data.SYSTEM_PROMPT + "\n" + RULE,
    "reranker": RERANKER, "threshold": -2.16,
    "refusal": data.REFUSAL, "passages": passages}),
    encoding="utf-8")
(folder / "requirements.txt").write_text(
    "spaces\ntorch==2.13.0\ntransformers==5.27.1\n"
    "sentence-transformers==6.3.0\n")
meta = SpaceCardData(
    title="Handbook Search Demo", sdk="gradio",
    sdk_version="6.34.0", python_version="3.12",
    app_file="app.py", license="apache-2.0",
    models=[f"{OWNER}/handbook-retriever",
            f"{OWNER}/lantern-assistant", RERANKER],
    short_description="Answers from the Larch & Lantern handbook")
card = SpaceCard.from_template(
    meta, template_str="---\n{{ card_data }}\n---\n")
card.validate(repo_type="space")
card.save(folder / "README.md")

internal = {d["id"] for d in data.handbook(audience="internal")}
shipped = json.loads((folder / "passages.json").read_text())
print(len(shipped["passages"]), "passages from", len(public),
      "public documents; from internal ones:",
      sum(p["doc_id"] in internal for p in shipped["passages"]))

start = time.perf_counter()
os.environ["MODEL_DIR"] = str(folder.parent)  # local, until 74.6
sys.path.insert(0, str(folder))
import app                                    # the Space's app.py

_, url, _ = app.demo.launch(server_name="127.0.0.1",
                            server_port=21740,
                            prevent_thread_lock=True, quiet=True)
try:
    print(f"{app.device}: ready in "
          f"{time.perf_counter() - start:.0f} s")
    client = Client(url, verbose=False)
    for q in ("How long do I have to return a tent?",
              "Do you give a discount to students?"):
        print("Q:", q)
        show.say(show.safe(client.predict(q, api_name="/answer")),
                 indent="   ")
finally:
    app.demo.close(verbose=False)
