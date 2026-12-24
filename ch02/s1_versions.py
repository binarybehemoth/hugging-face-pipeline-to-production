from importlib.metadata import version

from lantern import show

names = ("huggingface_hub hf-xet transformers tokenizers "
         "safetensors kernels diffusers sentence-transformers "
         "timm datasets accelerate peft trl bitsandbytes "
         "optimum trackio gradio smolagents").split()  # map order
pairs = [(name, version(name)) for name in names]
rows = [a + b for a, b in zip(pairs[:9], pairs[9:])]
show.table(rows, headers=["package", "version"] * 2)
print("under them all: torch", version("torch"))
