import json
import shutil

from huggingface_hub import EvalResult, ModelCard, ModelCardData

import lantern
from ch38.router import ensure_router
from lantern import show

res = json.loads(lantern.work("ch69/results.json").read_text())
repo = lantern.work("ch69/ticket-router")
for name in ("config.json", "model.safetensors", "tokenizer.json",
             "tokenizer_config.json"):    # not training_args.bin
    shutil.copy2(ensure_router() / name, repo / name)
meta = ModelCardData(
    language="en", license="apache-2.0",
    library_name="transformers",
    pipeline_tag="text-classification",
    base_model="distilbert/distilbert-base-uncased",
    base_model_relation="finetune", tags=["support-tickets"],
    datasets=["your-name/larch-tickets"],
    model_name="ticket-router", eval_results=[EvalResult(
        task_type="text-classification", metric_type="accuracy",
        metric_value=round(res["accuracy"]["value"], 3),
        dataset_type="your-name/larch-tickets",
        dataset_name="Larch & Lantern tickets",
        dataset_split="test")])
rows = [f"| {k} | {v['value']:.3f} | {v['low']:.3f}-"
        f"{v['high']:.3f} |" for k, v in res.items()
        if isinstance(v, dict)]
body = "\n".join([
    "# Ticket router", "",
    "Routes an English support ticket of the fictional shop"
    " Larch & Lantern to one of eight intents. Send tickets with"
    " p < 0.8 to a person. Trained on 2,000 synthetic tickets;"
    " not tested on any other shop's tickets.", "",
    "| Metric (600 test tickets) | Value | 95% interval |",
    "|---|---|---|", *rows])
card = ModelCard(f"---\n{meta.to_yaml()}\n---\n\n{body}\n")
card.validate()                   # the Hub's own check, anonymous
card.save(repo / "README.md")
for f in sorted(repo.iterdir()):
    print(f"{f.name:22} {show.size(f.stat().st_size):>8}")
print(f"valid card: {len(meta.to_yaml().splitlines())} lines of"
      f" metadata, {len(rows)} results with intervals")
