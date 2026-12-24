from transformers import AutoModelForTokenClassification

model, info = AutoModelForTokenClassification.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M-Instruct", output_loading_info=True)
print(type(model).__name__, f"{model.num_parameters():,}")
print("missing:", sorted(info["missing_keys"]))
print("unexpected:", sorted(info["unexpected_keys"]))
print("labels:", model.config.num_labels, "| head:", model.score)
