from huggingface_hub import get_safetensors_metadata

meta = get_safetensors_metadata(
    "HuggingFaceTB/SmolLM2-1.7B-Instruct", token=False)
print("sharded:", meta.sharded, "| parameters:",
      meta.parameter_count)
tensors = meta.files_metadata["model.safetensors"].tensors
name, t = max(tensors.items(), key=lambda x: x[1].parameter_count)
print(len(tensors), "tensors; largest:", name, t.dtype, t.shape)
gb = sum(meta.parameter_count.values()) * 2 / 1e9
print(f"weights in 16-bit: {gb:.2f} GB")
