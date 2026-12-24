"""Answer to exercise 1: the tiles and image tokens of SmolVLM at longest_edge 768."""
from PIL import Image
from transformers import AutoProcessor

from lantern import data

proc = AutoProcessor.from_pretrained(
    "HuggingFaceTB/SmolVLM-256M-Instruct")
photo = Image.open(data.photos()[3]["path"])       # P-04, 512 x 512
msgs = [{"role": "user", "content": [
    {"type": "image", "image": photo},
    {"type": "text", "text": "What is in this photo?"}]}]
image_id = proc.tokenizer.convert_tokens_to_ids(proc.image_token)
for edge in (512, 768, 1024, 1536, 2048):
    inputs = proc.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
        processor_kwargs={"size": {"longest_edge": edge}})
    tiles = inputs["pixel_values"].shape[1]
    n_image = int((inputs["input_ids"] == image_id).sum())
    print(f"longest_edge {edge:4}: tiles {tiles:2}, image tokens {n_image:5,}")
