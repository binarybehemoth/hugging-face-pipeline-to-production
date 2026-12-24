from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import lantern
from ch44.lora import (ensure_adapter, replies, style_report,
                       test_chats)
from ch46.assistant import ensure_assistant
from lantern import show

lantern.hw.cap_gpu_memory()
MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
prompts, refs = test_chats()                 # the 100 test chats
base = AutoModelForCausalLM.from_pretrained(MODEL,
                                            device_map="auto")
model = PeftModel.from_pretrained(base, ensure_adapter(),
                                  adapter_name="lora44")  # ch. 44
sft = ensure_assistant().parent / "assistant-adapter"   # ch. 46
model.load_adapter(sft, adapter_name="sft46")
q = model.base_model.model.model.layers[0].self_attn.q_proj


def row(name, error="-", seconds="-"):
    model.set_adapter(name)
    report = style_report(replies(model, tok, prompts), refs)
    return {"adapter": name, "rank": model.peft_config[name].r,
            "error": error, "built": seconds,
            "style": report["house style"],
            "words": report["words"]}


rows = [row("lora44"), row("sft46")]
for kind in ("linear", "cat", "svd"):
    with lantern.hw.Timer() as timer:
        model.add_weighted_adapter(["lora44", "sft46"],
                                   [0.5, 0.5], kind,
                                   combination_type=kind)
    exact = (0.5 * q.get_delta_weight("lora44")
             + 0.5 * q.get_delta_weight("sft46"))
    diff = q.get_delta_weight(kind) - exact
    error = f"{diff.norm() / exact.norm():.3f}"
    rows.append(row(kind, error, f"{timer.seconds:.1f} s"))
show.table(rows, floats=2)
