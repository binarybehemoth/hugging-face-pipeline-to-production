from collections import Counter

from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import hw, work

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
msgs = [{"role": "user", "content": "What makes a tent warm?"}]
enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                              return_tensors="pt")
folder, n = work("ch20/offload"), 20
for gpu, cpu in [("3GiB", "8GiB"), ("520MiB", "8GiB"),
                 ("345MiB", "8GiB"), ("175MiB", "8GiB"),
                 ("345MiB", "100MiB")]:
    model = AutoModelForCausalLM.from_pretrained(
        repo, device_map="auto", max_memory={0: gpu, "cpu": cpu},
        offload_folder=folder)
    where = getattr(model, "hf_device_map", {"": 0})
    e = enc.to(model.device)
    model.generate(**e, max_new_tokens=2, do_sample=False)
    with hw.peak() as gen:
        model.generate(**e, max_new_tokens=n, min_new_tokens=n,
                       do_sample=False)
    print(f"GPU {gpu:6} CPU {cpu:6}",
          dict(Counter(where.values())),
          f"{n / gen.seconds:4.1f} tok/s")
    del model
    hw.free()
print("files in offload_folder:", len(list(folder.iterdir())))
