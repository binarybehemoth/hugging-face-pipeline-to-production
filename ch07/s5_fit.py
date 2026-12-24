import torch
from huggingface_hub import model_info
from transformers import AutoModelForCausalLM, AutoTokenizer

from lantern import hw

BYTES = {"F32": 4, "BF16": 2, "F16": 2, "I8": 1, "U8": 1}
MB = 2**20
device = hw.device()
free = hw.gpu_free_mb() or 0
print(f"{device} | free GPU memory: {free:,.0f} MB")
msgs = [{"role": "user", "content": "Pack for a winter hike."}]
print(f"{'model':21} {'dtype':8} predicted loaded  peak  (MB)")
for repo in ["HuggingFaceTB/SmolLM2-135M-Instruct",
             "HuggingFaceTB/SmolLM2-360M-Instruct"]:
    counts = model_info(repo, expand=["safetensors"]).safetensors
    pred = sum(n * BYTES[t] for t, n in counts.parameters.items())
    before = torch.cuda.memory_allocated()
    model = AutoModelForCausalLM.from_pretrained(
        repo, device_map=device)
    tok = AutoTokenizer.from_pretrained(repo)
    loaded = torch.cuda.memory_allocated() - before
    ids = tok.apply_chat_template(
        msgs, add_generation_prompt=True, return_tensors="pt",
        return_dict=True).to(device)
    with hw.peak() as p:
        model.generate(**ids, max_new_tokens=128, do_sample=False,
                       min_new_tokens=128)
    print(f"{repo[14:]:21} {str(model.dtype)[6:]:8} "
          f"{pred / MB:9.0f} {loaded / MB:6.0f} {p.gpu_mb:5.0f}")
    del model
    hw.free()
