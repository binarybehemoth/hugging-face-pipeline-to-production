from transformers import AutoTokenizer

import lantern

smol = AutoTokenizer.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M-Instruct")
print(f"bos {smol.bos_token} = {smol.bos_token_id}, "
      f"eos {smol.eos_token} = {smol.eos_token_id}, "
      f"pad {smol.pad_token} = {smol.pad_token_id}")
lantern.show.tokens(smol, "<|im_start|>user")
split = smol("<|im_start|>user", split_special_tokens=True)
print(smol.convert_ids_to_tokens(split["input_ids"]))
