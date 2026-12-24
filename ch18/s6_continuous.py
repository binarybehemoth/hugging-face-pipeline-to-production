from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import ContinuousBatchingConfig

from lantern import data, hw

repo = "HuggingFaceTB/SmolLM2-360M-Instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo,
                                             device_map="auto")
ask = "Reply to this customer in one sentence: "
chats = [[{"role": "user", "content": ask + t["text"]}]
         for t in data.tickets("test")[:16]]

ids = [tok.apply_chat_template(c, add_generation_prompt=True)
       ["input_ids"] for c in chats]
cfg = ContinuousBatchingConfig(max_batch_tokens=1024,
                               use_cuda_graph=False,
                               auto_switch_to_flash=False)
with hw.peak() as p:
    results = model.generate_batch(ids, max_new_tokens=40,
                                   continuous_batching_config=cfg,
                                   warmup=False)
outs = list(results.values())
n = sum(len(o.generated_tokens) for o in outs)
print(len(results), "results, keys", list(results)[:3], "...")
print(f"{p.seconds:.1f} s, {n} new tokens,"
      f" peak {p.gpu_mb:.0f} MB")
