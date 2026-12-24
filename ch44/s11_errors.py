import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern
from lantern import show

small = "HuggingFaceTB/SmolLM2-135M-Instruct"
def load(name=small):
    return AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.float32)

def attempt(label, action):
    try:
        action()
        print(f"[{label}] no error")
    except Exception as e:
        first = str(e).splitlines()[0]
        show.say(f"[{label}] {type(e).__name__}: {first}")

attempt("DistilBERT names", lambda: get_peft_model(
    load(), LoraConfig(target_modules=["q_lin", "v_lin"])))
folder = lantern.work("ch44/adapter-135m")
get_peft_model(load(), LoraConfig()).save_pretrained(folder)
attempt("other base", lambda: PeftModel.from_pretrained(
    load("HuggingFaceTB/SmolLM2-360M-Instruct"), folder))

tok = AutoTokenizer.from_pretrained(small)
tok.add_tokens(["<order_id>"])          # one new token
new_row = {"embed_tokens": [len(tok) - 1]}
for extra in ({}, {"trainable_token_indices": new_row}):
    model = load()
    model.resize_token_embeddings(len(tok))
    model = get_peft_model(model, LoraConfig(**extra))
    trainable = model.get_nb_trainable_parameters()[0]
    label = ", ".join(extra) or "LoRA alone"
    print(f"{label}: {trainable:,} trainable")
