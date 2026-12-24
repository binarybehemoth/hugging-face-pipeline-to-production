import warnings

import bitsandbytes as bnb
from peft import PeftModel

import lantern
from ch44.lora import replies, style_report, test_chats
from ch45.qlora import ensure_qlora, load_4bit
from lantern import hw, show


def codes(model):                   # 4-bit codes, layer by layer
    return [m.weight.data.cpu() for m in model.modules()
            if isinstance(m, bnb.nn.Linear4bit)]


hw.cap_gpu_memory()
prompts, refs = test_chats()        # the 100 test conversations
model, tok = load_4bit(lantern.work("ch45/merged-1.7b"))
fresh = style_report(replies(model, tok, prompts), refs)
del model
hw.free()

model, tok = load_4bit()            # the original NF4 base
old = codes(model)
model = PeftModel.from_pretrained(model, ensure_qlora())
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    model = model.merge_and_unload()  # into the 4-bit layers
moved = total = 0
for a, b in zip(old, codes(model)):  # two codes in each byte
    moved += int(((a >> 4) != (b >> 4)).sum())
    moved += int(((a & 15) != (b & 15)).sum())
    total += 2 * a.numel()
show.say(f"{len(w)} warnings; the first: {w[0].message}")
print(f"4-bit codes changed by the merge: {moved:,} of {total:,}")
inplace = style_report(replies(model, tok, prompts), refs)
show.table([[k, fresh[k], inplace[k]] for k in fresh], floats=2,
           headers=["on 100 test chats", "16-bit merge",
                    "4-bit merge"])
