from huggingface_hub import ModelCard

from ch74.release import build

ADAPTER = {
    "name": "lantern-assistant-1.7b-adapter",
    "source": "ch45.qlora:ensure_qlora",
    "allow": ["adapter_model.safetensors", "adapter_config.json"],
    "base": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "relation": "adapter", "library": "peft",
    "task": "text-generation", "license": "apache-2.0",
    "summary": "A QLoRA adapter that gives SmolLM2-1.7B-Instruct "
               "the shop's house style.",
    "results": "100 test chats in 4-bit: house style 0.99 (base "
               "0.02), token F1 0.19 (base 0.17); refuses 13% of "
               "answerable questions."}
folder = build(ADAPTER)
for f in sorted(folder.iterdir()):
    print(f"{f.name:28}{f.stat().st_size:>12,}")
meta = ModelCard.load(folder / "README.md").data
print(meta.library_name, meta.base_model_relation, meta.base_model)
