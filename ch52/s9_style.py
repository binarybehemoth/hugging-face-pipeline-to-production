import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          BitsAndBytesConfig)

from ch44.lora import replies, test_chats
from ch46.assistant import ensure_assistant
from ch50.metrics import bootstrap_ci
from ch51.judge import style_and_content
from lantern import data, hw, show

folder = ensure_assistant()                 # the merged 360M
tok = AutoTokenizer.from_pretrained(folder)
prompts, refs = test_chats()                # the 100 test chats
nf4 = BitsAndBytesConfig(load_in_4bit=True,
                         bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16)
keys = ["style_ok", "tag_right", "token_f1", "refused", "words"]
table = {k: [k] for k in keys + ["seconds"]}
hits = {"house style": {}, "right tag": {}}
for name, config in [("bf16", None), ("nf4", nf4)]:
    hw.free()
    model = AutoModelForCausalLM.from_pretrained(
        folder, device_map="auto", quantization_config=config)
    with hw.Timer() as t:
        texts = replies(model, tok, prompts)
    scores = style_and_content(texts, refs)
    for k in keys:
        table[k].append(scores[k])
    table["seconds"].append(round(t.seconds))
    hits["house style"][name] = [data.check_style(x)["ok"]
                                 for x in texts]
    hits["right tag"][name] = [
        data.source_tag(x) == data.source_tag(r)
        for x, r in zip(texts, refs)]
    del model
show.table(list(table.values()),
           headers=["measure", "bf16", "nf4"], floats=2)
target = [True] * len(refs)                 # per-chat hits
for label, hit in hits.items():
    d = bootstrap_ci(target, hit["nf4"], y_pred_b=hit["bf16"])
    print(f"{label}, nf4 - bf16: {d['diff']:+.2f}"
          f" (95% CI {d['low']:+.2f} to {d['high']:+.2f})")
