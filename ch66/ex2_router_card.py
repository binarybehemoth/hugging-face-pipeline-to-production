from huggingface_hub import ModelCardData, try_to_load_from_cache

data = ModelCardData(
    license="apache-2.0",
    base_model="distilbert/distilbert-base-uncased",
    base_model_relation="finetune",
    datasets=["your-name/larch-tickets"],
    library_name="transformers", pipeline_tag="text-classification")
print(data.to_yaml())
base = "distilbert/distilbert-base-uncased"
for name in ("LICENSE", "NOTICE"):
    path = try_to_load_from_cache(base, name)
    print(name, "in the base repository:", isinstance(path, str))
