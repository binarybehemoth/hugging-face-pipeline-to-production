"""Answer to exercise 2 of Chapter 20: s3_offload.py with the GPU
capped at 60% of the 360M model's 690 MB (GPU, about 20 s)."""
from collections import Counter

from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import hw

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
msgs = [{"role": "user", "content": "What makes a tent warm?"}]
enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt")
n = 20
for gpu in ("3GiB", "414MiB"):
    model = AutoModelForCausalLM.from_pretrained(
        repo, device_map="auto", max_memory={0: gpu, "cpu": "8GiB"})
    where = getattr(model, "hf_device_map", {"": 0})
    e = enc.to(model.device)
    model.generate(**e, max_new_tokens=2, do_sample=False)
    with hw.peak() as gen:
        model.generate(**e, max_new_tokens=n, min_new_tokens=n,
                       do_sample=False)
    print(f"GPU {gpu:6}", dict(Counter(where.values())),
          f"{n / gen.seconds:4.1f} tok/s")
    del model
    hw.free()
