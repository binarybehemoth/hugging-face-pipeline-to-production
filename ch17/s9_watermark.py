import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          WatermarkDetector, WatermarkingConfig,
                          set_seed)

from lantern import hw, show

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)
msgs = [{"role": "user", "content": "Write a long, detailed guide"
         " to choosing and pitching a tent in bad weather."}]
enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt")
wm = WatermarkingConfig()          # bias 2.0, green list of 25%
detector = WatermarkDetector(model_config=model.config,
                             device="cpu", watermarking_config=wm)
rows = []
for label, kw in (("marked", {"watermarking_config": wm}),
                  ("plain", {})):
    set_seed(0)
    with hw.Timer() as t:
        out = model.generate(**enc, do_sample=True,
                             temperature=0.8, min_new_tokens=200,
                             max_new_tokens=200, **kw)
    new = out[:, enc["input_ids"].shape[1]:]
    text = tok.decode(new[0], skip_special_tokens=True)
    again = tok(text, add_special_tokens=False,
                return_tensors="pt")["input_ids"]
    for part, ids in (("200 tokens", new),
                      ("first 100", new[:, :100]),
                      ("re-tokenized", again)):
        r = detector(ids, return_dict=True)
        rows.append({"text": f"{label} ({t.seconds:.0f} s)",
                     "scored": part,
                     "green": float(r.green_fraction[0]),
                     "z": float(r.z_score[0]),
                     "flagged": bool(r.prediction[0])})
show.table(rows, floats=2)
