"""Chapter 74: the shop's release, as data and three functions.

PLAN holds the five model repositories, REPOS all eight in release
order (names without the namespace). build(item) assembles a clean
repository folder under lantern.work("ch74/release"); card_for(item)
writes its card; stage(item) creates the PRIVATE repository,
uploads the folder and tags v1.0 (needs an account).
"""
import importlib
import os
import shutil
from pathlib import Path

from huggingface_hub import (EvalResult, HfApi, ModelCard,
                             ModelCardData)
from huggingface_hub.utils import filter_repo_objects

import lantern

OWNER = "your-name"
IGNORE = ["README.md", "training_args.bin", "trainer_state.json",
          "checkpoint-*"]
TEMPLATE = """---
{{ card_data }}
---

# {{ name }}

{{ summary }} Larch & Lantern is a fictional outdoor-gear shop:
every training and test example is synthetic, and the model was
not tested on real customers' messages.

## Results

{{ results }}

## Use

{% if library == "gguf" -%}
`llama serve -hf {{ owner }}/{{ name }}:Q8_0` (llama.cpp)
{%- elif library == "sentence-transformers" -%}
`SentenceTransformer("{{ owner }}/{{ name }}")`
{%- elif library == "transformers.js" -%}
`pipeline("{{ task }}", "{{ owner }}/{{ name }}", { dtype: "q8" })`
in JavaScript
{%- else -%}
`pipeline("{{ task }}", model="{{ owner }}/{{ name }}")`
{%- endif %}

## Changelog

| Date | Version | Change |
|---|---|---|
| 2026-12-23 | v1.0 | First release |
"""

PLAN = [
    {"name": "ticket-router",
     "source": "ch38.router:ensure_router",
     "allow": ["*.json", "*.safetensors"],
     "base": "distilbert/distilbert-base-uncased",
     "relation": "finetune", "library": "transformers",
     "task": "text-classification", "license": "apache-2.0",
     "datasets": [f"{OWNER}/larch-tickets"],
     "eval": [EvalResult(
         task_type="text-classification", metric_type="accuracy",
         metric_value=0.922, dataset_type=f"{OWNER}/larch-tickets",
         dataset_name="Larch & Lantern tickets",
         dataset_split="test")],
     "extra": {"widget": [{      # shown when no provider serves it
         "text": "The lid of my new cook pot came with a dent.",
         "output": [{"label": "defect", "score": 0.92},
                    {"label": "shipping", "score": 0.03}]}]},
     "summary": "Routes an English support ticket to one of eight "
                "intents; send tickets with p < 0.8 to a person.",
     "results": "Accuracy 0.922 (95% interval 0.900-0.942), "
                "macro-F1 0.908 (0.880-0.932), 600 test tickets."},
    {"name": "ticket-router-onnx",
     "source": "ch54.export:ensure_onnx",
     "allow": ["*.json", "onnx/model_quantized.onnx"],
     "base": f"{OWNER}/ticket-router", "relation": "quantized",
     "library": "transformers.js", "task": "text-classification",
     "license": "apache-2.0",
     "summary": "The ticket router as int8 ONNX for the browser.",
     "results": "Accuracy 0.920 on the 600 test tickets "
                "(float32: 0.922); 589 of 600 labels agree."},
    {"name": "handbook-retriever",
     "source": "ch48.retriever:ensure_retriever",
     "base": "BAAI/bge-small-en-v1.5", "relation": "finetune",
     "library": "sentence-transformers",
     "task": "sentence-similarity", "license": "mit",
     "summary": "Embeds questions and passages of the shop's "
                "handbook for search.",
     "results": "Recall@5 0.861, MRR@10 0.659 on 72 handbook "
                "questions (base model: 0.819, 0.612)."},
    {"name": "lantern-assistant",
     "source": "ch46.assistant:ensure_assistant",
     "base": "HuggingFaceTB/SmolLM2-360M-Instruct",
     "relation": "finetune", "library": "transformers",
     "task": "text-generation", "license": "apache-2.0",
     "extra": {"extra_gated_prompt": "This chat model was tuned "
               "on synthetic chats of a fictional shop.",
               "extra_gated_fields": {"Intended use": {
                   "type": "select",
                   "options": ["Learning", "Research", "Other"]}}},
     "summary": "Answers questions in the shop's house style and "
                "ends with a handbook source tag. Base model: "
                "[SmolLM2](https://arxiv.org/abs/2502.02737).",
     "results": "100 test chats: house style 0.99 (base 0.00), "
                "right source tag 0.06, token F1 0.20 (base 0.17); "
                "it refuses 7% of answerable questions."},
    {"name": "lantern-assistant-gguf",
     "source": "ch53.gguf:ensure_gguf",
     "args": [("Q4_K_M",), ("Q8_0",)],
     "allow": ["lantern-assistant-q4_k_m.gguf",
               "lantern-assistant-q8_0.gguf"],
     "base": f"{OWNER}/lantern-assistant", "relation": "quantized",
     "library": "gguf", "task": "text-generation",
     "license": "apache-2.0",
     "summary": "The assistant as GGUF files for llama.cpp.",
     "results": "House style / token F1 on 100 test chats: Q8_0 "
                "(368.5 MiB) 1.00 / 0.20, Q4_K_M (258.1 MiB) "
                "0.99 / 0.19. Prefer Q8_0 for this small model."},
]
REPOS = ([("larch-tickets", "dataset")]
         + [(item["name"], "model") for item in PLAN]
         + [("ticket-router-demo", "space"),
            ("handbook-search-demo", "space")])


def source(item):
    """The producer's folder; its ensure_* builds it if missing."""
    module, name = item["source"].split(":")
    ensure = getattr(importlib.import_module(module), name)
    paths = [Path(ensure(*a)) for a in item.get("args", [()])]
    return paths[0] if paths[0].is_dir() else paths[0].parent


def card_for(item):
    meta = ModelCardData(
        language="en", license=item["license"],
        library_name=item["library"], pipeline_tag=item["task"],
        base_model=item["base"],
        base_model_relation=item["relation"],
        datasets=item.get("datasets"), tags=["larch-lantern"],
        eval_results=item.get("eval"),
        model_name=item["name"] if "eval" in item else None,
        **item.get("extra", {}))
    return ModelCard.from_template(meta, template_str=TEMPLATE,
                                   owner=OWNER, **item)


def build(item):
    src = source(item)
    out = lantern.work(f"ch74/release/{item['name']}")
    shutil.rmtree(out)
    out.mkdir()
    files = [p.relative_to(src).as_posix()
             for p in sorted(src.rglob("*")) if p.is_file()]
    for name in filter_repo_objects(
            files, allow_patterns=item.get("allow"),
            ignore_patterns=IGNORE):
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src / name, out / name)   # same bytes, no copy
        except OSError:
            shutil.copy2(src / name, out / name)
    card = card_for(item)
    card.validate()              # the Hub's own check, anonymous
    card.save(out / "README.md")
    return out


def stage(item, api=None):
    api = api or HfApi()
    repo_id = f"{OWNER}/{item['name']}"
    api.create_repo(repo_id, private=True, exist_ok=True)
    api.upload_folder(repo_id=repo_id, folder_path=build(item),
                      delete_patterns="*",
                      commit_message=f"{item['name']} v1.0")
    api.create_tag(repo_id, tag="v1.0", exist_ok=True,
                   tag_message="First public release")
