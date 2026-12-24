"""Exercise 4 of Chapter 17: how many watermarked tokens does the
detector need before z exceeds 3? Five prompts, default
WatermarkingConfig, T = 0.8, seed 0, 200 new tokens each."""
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          WatermarkDetector, WatermarkingConfig,
                          set_seed)

repo = "HuggingFaceTB/SmolLM2-135M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             dtype=torch.float32)
wm = WatermarkingConfig()
detector = WatermarkDetector(model_config=model.config, device="cpu",
                             watermarking_config=wm)
prompts = ["Write a long, detailed guide to choosing and pitching a "
           "tent in bad weather.",
           "Describe a rainy night in a tent.",
           "Explain how to care for a down sleeping bag.",
           "Write a product description for a two-person tent.",
           "Give advice for a first winter camping trip."]
for prompt in prompts:
    enc = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                  add_generation_prompt=True,
                                  return_tensors="pt")
    set_seed(0)
    out = model.generate(**enc, do_sample=True, temperature=0.8,
                         min_new_tokens=200, max_new_tokens=200,
                         watermarking_config=wm)
    new = out[:, enc["input_ids"].shape[1]:]
    first = None
    for k in range(10, 201, 5):
        r = detector(new[:, :k], return_dict=True)
        if first is None and float(r.z_score[0]) > 3:
            first = k
    z200 = float(detector(new, return_dict=True).z_score[0])
    print(f"{first} tokens to z > 3 (z at 200: {z200:.2f}) | "
          f"{prompt[:40]}")
