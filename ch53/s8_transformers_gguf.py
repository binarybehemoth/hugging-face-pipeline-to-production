from transformers import AutoModelForCausalLM

from lantern import hw, show, work

with hw.peak() as p:
    model = AutoModelForCausalLM.from_pretrained(
        "HuggingFaceTB/SmolLM2-360M-Instruct-GGUF",
        gguf_file="smollm2-360m-instruct-q8_0.gguf")
print("load:", p, "|", model.dtype)
print(model.model.layers[0].mlp.down_proj)
try:
    model.save_pretrained(work("ch53/from-gguf"))
except ValueError as e:
    print("ValueError:", show.cut(str(e), 54))
